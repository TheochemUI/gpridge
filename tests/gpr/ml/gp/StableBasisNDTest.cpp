// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
//
// Catch2 validation of the gradient-enhanced, d-dimensional HS-SVD stable basis
// StableBasisND (mirrors scripts/hssvd_gradient_prototype.py). Covers: cond
// collapse + off-node interpolation, the noisy-GP eigen-form vs a direct
// (K+sigma2 I) reference, the production Cartesian-force builder, the
// production-regime kernel match (descriptor standardization + eps = 1/l), and
// the randomized range finder (HMT) reproducing the dense factor.

#include <sys/stat.h>
#include <unistd.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../support/ExactBinary128.h"
#include "BorderedCertificateEnvelope.h"
#include "BorderedVarianceExactFixture.h"
#include "MpmathPosteriorVariance.h"
#include "gpr/linalg/CanonicalEigen.h"
#include "gpr/linalg/ExactSchur.h"
#include "gpr/linalg/LinalgThreads.h"
#include "gpr/linalg/TwoStageEigen.h"
#include "gpr/ml/gp/ExtendedReal.h"
#include "gpr/ml/gp/StableBasis.h"

// environ, processEnvironment and runExecutable are declared at file
// scope, above this namespace.
#include "RunExecutable.h"

namespace {
constexpr double EPS = 0.5;  // per-dim shape (flat -> ill-conditioned direct K)
constexpr double ALPHA = 1.0;
constexpr int DIM = 2;

class StablePosteriorVarianceScope {
public:
    StablePosteriorVarianceScope()
        : previous_(gpr::linalg::stablePosteriorVarianceEnabled())
    {
        gpr::linalg::configureStablePosteriorVariance(true);
    }
    ~StablePosteriorVarianceScope()
    {
        gpr::linalg::configureStablePosteriorVariance(previous_);
    }

private:
    bool previous_;
};

// Smooth test energy f(x) and its gradient on points X (M x DIM).
void target(const Eigen::MatrixXd& X, Eigen::VectorXd& f, Eigen::MatrixXd& g)
{
    const Eigen::Index m = X.rows();
    f.resize(m);
    g.resize(m, DIM);
    for (Eigen::Index i = 0; i < m; ++i) {
        const double x1 = X(i, 0), x2 = X(i, 1);
        const double env = std::exp(-0.1 * (x1 * x1 + x2 * x2));
        f(i) = std::sin(2.0 * x1) * env + 0.5 * std::cos(x2);
        g(i, 0) = 2.0 * std::cos(2.0 * x1) * env +
                  std::sin(2.0 * x1) * env * (-0.2 * x1);
        g(i, 1) = std::sin(2.0 * x1) * env * (-0.2 * x2) - 0.5 * std::sin(x2);
    }
}

// Dense gradient-enhanced kernel K_full = [[K_EE,K_Eg],[K_gE,K_gg]] (closed
// form) for the conditioning headline / reference.
Eigen::MatrixXd directKernelFull(const Eigen::MatrixXd& X)
{
    const int n = static_cast<int>(X.rows());
    const int nobs = n * (1 + DIM);
    Eigen::MatrixXd K(nobs, nobs);
    auto block = [&](int i, int k) {
        const Eigen::RowVectorXd d = X.row(i) - X.row(k);
        const double kij = std::exp(-EPS * EPS * d.squaredNorm());
        K(i, k) = kij;  // EE
        for (int b = 0; b < DIM; ++b) {
            K(i, n + k * DIM + b) = 2.0 * EPS * EPS * d(b) * kij;   // Eg
            K(n + i * DIM + b, k) = -2.0 * EPS * EPS * d(b) * kij;  // gE
        }
        for (int a = 0; a < DIM; ++a)
            for (int b = 0; b < DIM; ++b)
                K(n + i * DIM + a, n + k * DIM + b) =
                    (2.0 * EPS * EPS * (a == b ? 1.0 : 0.0) -
                     4.0 * EPS * EPS * EPS * EPS * d(a) * d(b)) *
                    kij;  // gg
    };
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k)
            block(i, k);
    return K;
}

// Cross-covariance k*(x*, obs) for ENERGY prediction, blocked [E | per-point
// grad] like y.
Eigen::MatrixXd kstarEnergy(const Eigen::MatrixXd& Xstar,
                            const Eigen::MatrixXd& X)
{
    const int ns = static_cast<int>(Xstar.rows());
    const int n = static_cast<int>(X.rows());
    Eigen::MatrixXd Ks(ns, n * (1 + DIM));
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < n; ++k) {
            const Eigen::RowVectorXd d = Xstar.row(i) - X.row(k);
            const double kij = std::exp(-EPS * EPS * d.squaredNorm());
            Ks(i, k) = kij;
            for (int b = 0; b < DIM; ++b)
                Ks(i, n + k * DIM + b) = 2.0 * EPS * EPS * d(b) * kij;
        }
    return Ks;
}

Eigen::MatrixXd directKernelCartesian(const Eigen::MatrixXd& X,
                                      const std::vector<Eigen::MatrixXd>& jac,
                                      double magn, bool component_major)
{
    const Eigen::Index n = X.rows();
    const Eigen::Index cdim = jac.empty() ? 0 : jac[0].cols();
    const Eigen::Index nobs = n + n * cdim;
    Eigen::MatrixXd K(nobs, nobs);
    auto grad_row = [&](Eigen::Index i, Eigen::Index c) {
        return component_major ? n + c * n + i : n + i * cdim + c;
    };
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            const Eigen::RowVectorXd dq = X.row(i) - X.row(j);
            const double kij = magn * std::exp(-dq.squaredNorm());
            K(i, j) = kij;
            for (Eigen::Index ci = 0; ci < cdim; ++ci) {
                const Eigen::VectorXd Ji =
                    jac[static_cast<std::size_t>(i)].col(ci);
                const Eigen::Index ri = grad_row(i, ci);
                K(ri, j) = -2.0 * Ji.dot(dq.transpose()) * kij;
                for (Eigen::Index cj = 0; cj < cdim; ++cj) {
                    const Eigen::VectorXd Jj =
                        jac[static_cast<std::size_t>(j)].col(cj);
                    const Eigen::Index rj = grad_row(j, cj);
                    if (ci == 0) K(i, rj) = 2.0 * dq.dot(Jj) * kij;
                    K(ri, rj) = (2.0 * Ji.dot(Jj) -
                                 4.0 * Ji.dot(dq.transpose()) * dq.dot(Jj)) *
                                kij;
                }
            }
        }
    }
    return K;
}

Eigen::MatrixXd kstarEnergyCartesian(const Eigen::MatrixXd& Xstar,
                                     const Eigen::MatrixXd& X,
                                     const std::vector<Eigen::MatrixXd>& jac,
                                     double magn, bool component_major)
{
    const Eigen::Index ns = Xstar.rows();
    const Eigen::Index n = X.rows();
    const Eigen::Index cdim = jac.empty() ? 0 : jac[0].cols();
    Eigen::MatrixXd Ks(ns, n + n * cdim);
    auto grad_col = [&](Eigen::Index i, Eigen::Index c) {
        return component_major ? n + c * n + i : n + i * cdim + c;
    };
    for (Eigen::Index i = 0; i < ns; ++i)
        for (Eigen::Index j = 0; j < n; ++j) {
            const Eigen::RowVectorXd dq = Xstar.row(i) - X.row(j);
            const double kij = magn * std::exp(-dq.squaredNorm());
            Ks(i, j) = kij;
            for (Eigen::Index c = 0; c < cdim; ++c) {
                const Eigen::VectorXd Jj =
                    jac[static_cast<std::size_t>(j)].col(c);
                Ks(i, grad_col(j, c)) = 2.0 * dq.dot(Jj) * kij;
            }
        }
    return Ks;
}

Eigen::MatrixXd directDescriptorGradientCartesian(
    const Eigen::MatrixXd& Xstar, const Eigen::MatrixXd& X,
    const std::vector<Eigen::MatrixXd>& jac, const Eigen::VectorXd& alpha,
    double magn, bool component_major)
{
    const Eigen::Index ns = Xstar.rows();
    const Eigen::Index n = X.rows();
    const Eigen::Index d = X.cols();
    const Eigen::Index cdim = jac.empty() ? 0 : jac[0].cols();
    Eigen::MatrixXd G = Eigen::MatrixXd::Zero(ns, d);
    auto grad_col = [&](Eigen::Index i, Eigen::Index c) {
        return component_major ? n + c * n + i : n + i * cdim + c;
    };
    for (Eigen::Index i = 0; i < ns; ++i)
        for (Eigen::Index j = 0; j < n; ++j) {
            const Eigen::RowVectorXd dq = Xstar.row(i) - X.row(j);
            const double kij = magn * std::exp(-dq.squaredNorm());
            G.row(i) += alpha(j) * (-2.0 * dq * kij);
            for (Eigen::Index c = 0; c < cdim; ++c) {
                const Eigen::RowVectorXd Jj =
                    jac[static_cast<std::size_t>(j)].col(c).transpose();
                const double dot = dq.dot(Jj);
                G.row(i) += alpha(grad_col(j, c)) *
                            (2.0 * Jj * kij - 4.0 * dot * dq * kij);
            }
        }
    return G;
}

Eigen::MatrixXd directDescriptorHessianVectorCartesian(
    const Eigen::MatrixXd& Xstar, const Eigen::MatrixXd& X,
    const std::vector<Eigen::MatrixXd>& jac, const Eigen::VectorXd& alpha,
    double magn, bool component_major, const Eigen::MatrixXd& directions)
{
    const Eigen::Index ns = Xstar.rows();
    const Eigen::Index n = X.rows();
    const Eigen::Index d = X.cols();
    const Eigen::Index cdim = jac.empty() ? 0 : jac[0].cols();
    Eigen::MatrixXd HV = Eigen::MatrixXd::Zero(ns, d);
    auto grad_col = [&](Eigen::Index i, Eigen::Index c) {
        return component_major ? n + c * n + i : n + i * cdim + c;
    };
    for (Eigen::Index i = 0; i < ns; ++i) {
        const Eigen::RowVectorXd v = directions.row(i);
        for (Eigen::Index j = 0; j < n; ++j) {
            const Eigen::RowVectorXd dq = Xstar.row(i) - X.row(j);
            const double kij = magn * std::exp(-dq.squaredNorm());
            const double dqv = dq.dot(v);
            HV.row(i) += alpha(j) * (-2.0 * v + 4.0 * dqv * dq) * kij;
            for (Eigen::Index c = 0; c < cdim; ++c) {
                const Eigen::RowVectorXd Jj =
                    jac[static_cast<std::size_t>(j)].col(c).transpose();
                const double a = dq.dot(Jj);
                const double Jv = Jj.dot(v);
                HV.row(i) += alpha(grad_col(j, c)) *
                             (-4.0 * dqv * Jj - 4.0 * Jv * dq - 4.0 * a * v +
                              8.0 * a * dqv * dq) *
                             kij;
            }
        }
    }
    return HV;
}

Eigen::MatrixXd jitteredGrid(int side, double lo, double hi, double jitter,
                             std::mt19937& rng)
{
    std::uniform_real_distribution<double> jd(-jitter, jitter);
    Eigen::MatrixXd X(side * side, DIM);
    int row = 0;
    for (int a = 0; a < side; ++a)
        for (int c = 0; c < side; ++c) {
            X(row, 0) = lo + (hi - lo) * a / (side - 1) + jd(rng);
            X(row, 1) = lo + (hi - lo) * c / (side - 1) + jd(rng);
            ++row;
        }
    return X;
}

// mpmath enclosure of s = k0 - k^T (K + sigma2 I)^{-1} k, returned as the
// binary64 numbers that bracket the exact value.
std::vector<std::pair<double, double>> mpmathSchurBrackets(
    const Eigen::MatrixXd& kernel, const Eigen::MatrixXd& columns,
    const Eigen::VectorXd& prior, double sigma2)
{
    const char* script_path = "/tmp/gpridge-mpmath-schur.py";
    const char* input_path = "/tmp/gpridge-mpmath-schur.json";
    const char* output_path = "/tmp/gpridge-mpmath-schur.out";
    const char* error_path = "/tmp/gpridge-mpmath-schur.err";
    {
        std::ofstream script(script_path);
        script << R"PY(
import json, sys
from mpmath import mp

mp.dps = 80

def hex_bound(n, power, negative):
    text = "{}{}p{:+d}".format("-" if negative else "", hex(int(n)), int(power))
    return float.fromhex(text)

def enclosing_doubles(value):
    value = mp.mpf(value)
    if value == 0:
        return 0.0, 0.0
    negative = value < 0
    magnitude = -value if negative else value
    exponent = int(mp.floor(mp.log(magnitude) / mp.log(2)))
    scale_exp = exponent - 52
    quotient = magnitude / mp.power(2, scale_exp)
    floor_n = int(mp.floor(quotient))
    exact = quotient == floor_n
    ceil_n = floor_n if exact else floor_n + 1
    lower = hex_bound(floor_n, scale_exp, False)
    upper = hex_bound(ceil_n, scale_exp, False)
    if negative:
        return hex_bound(ceil_n, scale_exp, True), hex_bound(floor_n, scale_exp, True)
    return lower, upper

payload = json.load(open(sys.argv[1]))
sigma2 = mp.mpf(payload["sigma2"])
rows = payload["K"]
kernel = mp.matrix(rows)
size = kernel.rows
system = kernel + sigma2 * mp.eye(size)
brackets = []
for column, k0 in zip(payload["columns"], payload["prior"]):
    rhs = mp.matrix(column)
    solved = mp.lu_solve(system, rhs)
    quad = mp.mpf(0)
    for i in range(size):
        quad += rhs[i] * solved[i]
    schur = mp.mpf(k0) - quad
    lower, upper = enclosing_doubles(schur)
    if not (mp.mpf(lower) <= schur <= mp.mpf(upper)):
        raise SystemExit("bracket does not contain the schur value")
    brackets.append({"lower": float.hex(lower), "upper": float.hex(upper)})
json.dump(brackets, open(sys.argv[2], "w"))
)PY";
    }
    {
        std::ofstream input(input_path);
        input << std::setprecision(17);
        input << "{\"sigma2\":" << sigma2 << ",\"K\":[";
        for (Eigen::Index row = 0; row < kernel.rows(); ++row) {
            if (row) input << ',';
            input << '[';
            for (Eigen::Index col = 0; col < kernel.cols(); ++col) {
                if (col) input << ',';
                input << kernel(row, col);
            }
            input << ']';
        }
        input << "],\"columns\":[";
        for (Eigen::Index col = 0; col < columns.cols(); ++col) {
            if (col) input << ',';
            input << '[';
            for (Eigen::Index row = 0; row < columns.rows(); ++row) {
                if (row) input << ',';
                input << columns(row, col);
            }
            input << ']';
        }
        input << "],\"prior\":[";
        for (Eigen::Index i = 0; i < prior.size(); ++i) {
            if (i) input << ',';
            input << prior(i);
        }
        input << "]}";
    }
    const char* python = std::getenv("GPR_MPMATH_PYTHON");
    if (python == nullptr || python[0] == '\0') {
        throw std::runtime_error(
            "GPR_MPMATH_PYTHON is unset; the bordered enclosure needs the "
            "Python Meson configured with the mpmath module");
    }
    if (runExecutable(python, {script_path, input_path, output_path},
                      error_path) != 0) {
        std::ifstream error(error_path);
        std::stringstream buffer;
        buffer << error.rdbuf();
        throw std::runtime_error("mpmath schur reference failed: " +
                                 buffer.str());
    }
    std::ifstream output(output_path);
    std::stringstream buffer;
    buffer << output.rdbuf();
    const std::string text = buffer.str();
    std::vector<std::pair<double, double>> brackets;
    std::size_t cursor = 0;
    while (true) {
        const std::size_t lower_key = text.find("\"lower\":", cursor);
        if (lower_key == std::string::npos) break;
        const std::size_t lower_quote = text.find('"', lower_key + 8);
        const std::size_t lower_end = text.find('"', lower_quote + 1);
        const std::size_t upper_key = text.find("\"upper\":", lower_end);
        const std::size_t upper_quote = text.find('"', upper_key + 8);
        const std::size_t upper_end = text.find('"', upper_quote + 1);
        const std::string lower_hex =
            text.substr(lower_quote + 1, lower_end - lower_quote - 1);
        const std::string upper_hex =
            text.substr(upper_quote + 1, upper_end - upper_quote - 1);
        brackets.emplace_back(std::strtod(lower_hex.c_str(), nullptr),
                              std::strtod(upper_hex.c_str(), nullptr));
        cursor = upper_end + 1;
    }
    if (static_cast<Eigen::Index>(brackets.size()) != columns.cols()) {
        throw std::runtime_error("mpmath schur reference returned " +
                                 std::to_string(brackets.size()) + " brackets");
    }
    return brackets;
}

void requireEnclosesMpmath(const gpr::StableBasisND& basis,
                           const Eigen::MatrixXd& kernel,
                           const Eigen::MatrixXd& columns,
                           const Eigen::VectorXd& prior, double sigma2)
{
    const auto report = basis.borderedNoiseReport(sigma2);
    REQUIRE(report.certified);
    const auto intervals = basis.noisyBorderedVarianceIntervals(
        columns, prior, sigma2, gpr::BorderedSchurSign::PreserveSigned);
    const auto truth =
        mpmathSchurBrackets(kernel, columns, prior, report.floored);
    REQUIRE(intervals.size() == truth.size());
    for (std::size_t i = 0; i < truth.size(); ++i) {
        INFO("column " << i << " floored " << report.floored << " interval "
                       << report.interval << " lower " << intervals[i].lower
                       << " upper " << intervals[i].upper << " truth ["
                       << truth[i].first << ", " << truth[i].second << "]");
        CHECK(intervals[i].lower <= truth[i].first);
        CHECK(intervals[i].upper >= truth[i].second);
    }
}

TEST_CASE("StableBasisND: an interpreter path with a quote is one argument",
          "[hssvd][argv]")
{
    std::string directory_template =
        (std::filesystem::temp_directory_path() / "gpridge-argv-XXXXXX")
            .string();
    REQUIRE(mkdtemp(directory_template.data()) != nullptr);
    const std::filesystem::path directory(directory_template);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup()
        {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
    } cleanup{directory};
    const std::filesystem::path program = directory / "py'thon";
    {
        std::ofstream script(program);
        script << "#!/bin/sh\n"
                  "out=$1\n"
                  "shift\n"
                  "{\n"
                  "printf '%s\\n' \"$0\"\n"
                  "printf '%s\\n' \"$@\"\n"
                  "} > \"$out\"\n";
        REQUIRE(script.good());
    }
    REQUIRE(chmod(program.c_str(), 0755) == 0);
    const std::filesystem::path record = directory / "argv.txt";
    const std::filesystem::path capture = directory / "capture.txt";
    const std::string quoted = "a'b c";
    const int status = runExecutable(
        program.string(), {record.string(), quoted}, capture.string());
    REQUIRE(status == 0);
    std::ifstream input(record);
    std::string line;
    std::vector<std::string> lines;
    while (std::getline(input, line))
        lines.push_back(line);
    REQUIRE(lines.size() == 2);
    CHECK(lines[0] == program.string());
    CHECK(lines[1] == quoted);
}
}  // namespace

TEST_CASE("StableBasisND: GPU eigensolver is single-process only",
          "[hssvd][mpi][cusolver]")
{
    CHECK_FALSE(gpr::detail::useGpuEigensolverForProcessCount(-1));
    CHECK_FALSE(gpr::detail::useGpuEigensolverForProcessCount(0));
    CHECK(gpr::detail::useGpuEigensolverForProcessCount(1));
    CHECK_FALSE(gpr::detail::useGpuEigensolverForProcessCount(2));
    CHECK_FALSE(gpr::detail::useGpuEigensolverForProcessCount(4));
}

TEST_CASE("StableBasisND: GPU full solve supersedes CPU kernel append",
          "[hssvd][append][cusolver]")
{
    CHECK(gpr::detail::useRankBlockKernelAppend(
        /*gpu_full_eigensolver_available=*/false));
    CHECK_FALSE(gpr::detail::useRankBlockKernelAppend(
        /*gpu_full_eigensolver_available=*/true));
}

TEST_CASE("StableBasisND: cond collapse + off-node interpolation + noisy GP",
          "[hssvd][nd]")
{
    std::mt19937 rng(0);
    const Eigen::MatrixXd X = jitteredGrid(6, -1.8, 1.8, 0.12, rng);  // M=36
    const int M = static_cast<int>(X.rows());
    Eigen::VectorXd f;
    Eigen::MatrixXd g;
    target(X, f, g);
    Eigen::VectorXd y(M * (1 + DIM));
    y.head(M) = f;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < DIM; ++j)
            y(M + i * DIM + j) = g(i, j);

    const Eigen::MatrixXd K = directKernelFull(X);
    Eigen::JacobiSVD<Eigen::MatrixXd> ksvd(K);
    const double condK =
        ksvd.singularValues()(0) /
        ksvd.singularValues()(ksvd.singularValues().size() - 1);

    gpr::StableBasisND sb;
    Eigen::VectorXd eps = Eigen::VectorXd::Constant(DIM, EPS);
    sb.factorize(X, eps, ALPHA, /*max_degree=*/22, /*gradient_enhanced=*/true);
    const double condPsi = sb.conditionNumber();
    const Eigen::VectorXd b = sb.solve(y);

    const Eigen::MatrixXd Xt = jitteredGrid(9, -1.6, 1.6, 0.0, rng);
    Eigen::VectorXd ft;
    Eigen::MatrixXd gt;
    target(Xt, ft, gt);

    SECTION("conditioning + off-node accuracy")
    {
        const double e_err =
            (sb.predictEnergy(Xt, b) - ft).cwiseAbs().maxCoeff();
        const double g_err =
            (sb.predictGradient(Xt, b) - gt).cwiseAbs().maxCoeff();
        const Eigen::VectorXd e_tr = sb.predictEnergy(X, b);
        const Eigen::MatrixXd g_tr = sb.predictGradient(X, b);
        const double train_rmse =
            std::sqrt(((e_tr - f).squaredNorm() + (g_tr - g).squaredNorm()) /
                      (M * (1 + DIM)));
        INFO("cond(K)=" << condK << " cond(Psi)=" << condPsi
                        << " e_err=" << e_err << " g_err=" << g_err
                        << " train_rmse=" << train_rmse);
        CHECK(condPsi < condK / 1e6);  // O(1) vs the ill-conditioned direct K
        CHECK(e_err < 1e-4);
        CHECK(g_err < 1e-4);
        CHECK(train_rmse < 1e-7);
    }

    SECTION("noisy-GP eigen-form vs direct (K + sigma2 I)")
    {
        const double sigma2 = 1e-4;
        Eigen::MatrixXd Kreg = K;
        Kreg.diagonal().array() += sigma2;
        const Eigen::LDLT<Eigen::MatrixXd> ldlt(Kreg);
        const Eigen::VectorXd alpha_ref = ldlt.solve(y);

        const double alpha_err =
            (sb.solveNoisy(y, sigma2) - alpha_ref).cwiseAbs().maxCoeff();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Kreg);
        const double logdet_err = std::abs(
            sb.logDetNoisy(sigma2) - es.eigenvalues().array().log().sum());

        const Eigen::MatrixXd Ks = kstarEnergy(Xt, X);
        const double mu_err =
            (sb.posteriorMeanEnergy(Xt, sb.solveNoisy(y, sigma2)) -
             Ks * alpha_ref)
                .cwiseAbs()
                .maxCoeff();
        const Eigen::MatrixXd KinvKs = ldlt.solve(Ks.transpose());
        Eigen::VectorXd var_ref(Xt.rows());
        for (Eigen::Index i = 0; i < Xt.rows(); ++i)
            var_ref(i) = 1.0 - Ks.row(i).dot(KinvKs.col(i));
        const double var_err =
            (sb.posteriorVarianceEnergy(Xt, sigma2) - var_ref)
                .cwiseAbs()
                .maxCoeff();
        INFO("alpha_err=" << alpha_err << " logdet_err=" << logdet_err
                          << " mu_err=" << mu_err << " var_err=" << var_err);
        CHECK(alpha_err < 1e-6);
        CHECK(logdet_err < 1e-6);
        CHECK(mu_err < 1e-7);
        CHECK(var_err < 1e-7);
    }

    SECTION("factorizeGPCartesian (identity Jacobians) reproduces the solve")
    {
        const double sigma2 = 1e-4;
        Eigen::MatrixXd Kreg = K;
        Kreg.diagonal().array() += sigma2;
        const Eigen::LDLT<Eigen::MatrixXd> ldlt(Kreg);
        const Eigen::VectorXd alpha_ref = ldlt.solve(y);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Kreg);
        const double logdet_ref = es.eigenvalues().array().log().sum();

        std::vector<Eigen::MatrixXd> jac(M,
                                         Eigen::MatrixXd::Identity(DIM, DIM));
        gpr::StableBasisND sbc;
        sbc.factorizeGPCartesian(X, eps, ALPHA, /*overall_scale=*/1.0,
                                 /*max_degree=*/22, jac);
        const double alphaC_err =
            (sbc.solveNoisy(y, sigma2) - alpha_ref).cwiseAbs().maxCoeff();
        const double logdetC_err =
            std::abs(sbc.logDetNoisy(sigma2) - logdet_ref);
        INFO("cond(Psi_cart)=" << sbc.conditionNumber() << " alphaC_err="
                               << alphaC_err << " logdetC_err=" << logdetC_err);
        CHECK(sbc.conditionNumber() < 10.0);
        CHECK(alphaC_err < 1e-6);
        CHECK(logdetC_err < 1e-6);
    }
}

TEST_CASE("StableBasisND: cancellation-free posterior mean (no large alpha)",
          "[hssvd][predict]")
{
    // The reduced coeff p = S^2/(S^2+sigma2) (Psi^T y) feeds
    // predictEnergy(x*,p) to give the SAME posterior mean as k*(x*)^T alpha,
    // but without ever forming alpha = (K+sigma2 I)^{-1} y (whose entries cause
    // the cancellation fragility). Validate equality to the direct alpha-form
    // AND that max|p| << max|alpha|.
    std::mt19937 rng(0);
    const Eigen::MatrixXd X = jitteredGrid(6, -1.8, 1.8, 0.12, rng);  // M=36
    const int M = static_cast<int>(X.rows());
    Eigen::VectorXd f;
    Eigen::MatrixXd g;
    target(X, f, g);
    Eigen::VectorXd y(M * (1 + DIM));
    y.head(M) = f;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < DIM; ++j)
            y(M + i * DIM + j) = g(i, j);

    const Eigen::MatrixXd K = directKernelFull(X);
    const double sigma2 = 1e-7;  // tiny noise -> large alpha (the fragility)
    Eigen::MatrixXd Kreg = K;
    Kreg.diagonal().array() += sigma2;
    const Eigen::VectorXd alpha_ref = Kreg.ldlt().solve(y);

    const Eigen::MatrixXd Xt = jitteredGrid(5, -1.6, 1.6, 0.0, rng);
    const Eigen::MatrixXd Ks = kstarEnergy(Xt, X);
    const Eigen::VectorXd mu_ref = Ks * alpha_ref;  // k*^T alpha (cancellation)

    gpr::StableBasisND sb;
    Eigen::VectorXd eps = Eigen::VectorXd::Constant(DIM, EPS);
    sb.factorize(X, eps, ALPHA, /*max_degree=*/22, /*gradient_enhanced=*/true);
    const Eigen::VectorXd p = sb.posteriorMeanReducedCoeffs(y, sigma2);
    const Eigen::VectorXd mu_cf = sb.predictEnergy(Xt, p);  // A_E W p, no alpha

    const double mu_err =
        (mu_cf - mu_ref).cwiseAbs().maxCoeff() / (mu_ref.norm() + 1e-300);
    INFO("max|alpha|=" << alpha_ref.cwiseAbs().maxCoeff() << " max|p|="
                       << p.cwiseAbs().maxCoeff() << " relErr(mu)=" << mu_err);
    CHECK(mu_err < 1e-6);  // same mean as the direct alpha-form
    CHECK(p.cwiseAbs().maxCoeff() <
          alpha_ref.cwiseAbs().maxCoeff());  // smaller intermediate
}

TEST_CASE("StableBasisND: production-regime kernel match (eps = 1/l)",
          "[hssvd][kernel]")
{
    // Production descriptors are OFFSET inverse distances with a SMALL
    // per-feature std, so the length scale l_k = std(q_k) is small and the
    // Mercer shape eps_k = 1/l_k is large -- raw, un-centered q sits many
    // eps-lengths from the Hermite-Mercer origin and the graded-degree-24
    // expansion under-resolves the kernel. Standardizing q~ = (q-mean)/l with
    // the UNIT shape eps~ = 1 gives the IDENTICAL kernel value in the
    // convergent regime. (SexpatCF uses two_inv_l2 = 2/l^2 inside
    // exp(-0.5 dist_sq) -> kernel exp(-(1/l^2) dq^2), so eps = 1/l.)
    const int d = 3, n = 10;
    std::mt19937 rng(7);
    std::normal_distribution<double> nd(0.0, 1.0);
    const double mu[3] = {0.62, 0.48, 0.35};
    const double sd[3] = {0.15, 0.10, 0.22};
    Eigen::MatrixXd Q(n, d);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < d; ++k)
            Q(i, k) = mu[k] + sd[k] * nd(rng);

    Eigen::VectorXd l(d), mean(d);
    for (int k = 0; k < d; ++k) {
        mean(k) = Q.col(k).mean();
        l(k) = std::sqrt((Q.col(k).array() - mean(k)).square().sum() / n);
    }
    const double magn = 1.7;
    Eigen::MatrixXd Kref(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int k = 0; k < d; ++k) {
                const double dk = (Q(i, k) - Q(j, k)) / l(k);
                s += dk * dk;  // (Delta q / l)^2, no 0.5: eps = 1/l
            }
            Kref(i, j) = magn * std::exp(-s);
        }

    std::vector<Eigen::MatrixXd> jac(n, Eigen::MatrixXd::Identity(d, d));
    auto eeRelErr = [&](const gpr::StableBasisND& sb) {
        return (sb.reconstructKernel(false).topLeftCorner(n, n) - Kref).norm() /
               (Kref.norm() + 1e-300);
    };

    Eigen::VectorXd eps_raw(d);
    for (int k = 0; k < d; ++k)
        eps_raw(k) = 1.0 / l(k);
    gpr::StableBasisND raw;
    raw.factorizeGPCartesian(Q, eps_raw, ALPHA, magn, /*max_degree=*/24, jac);
    const double raw_err = eeRelErr(raw);

    Eigen::MatrixXd Qs(n, d);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < d; ++k)
            Qs(i, k) = (Q(i, k) - mean(k)) / l(k);
    const Eigen::VectorXd eps_unit = Eigen::VectorXd::Constant(d, 1.0);
    gpr::StableBasisND norm;
    norm.factorizeGPCartesian(Qs, eps_unit, ALPHA, magn, /*max_degree=*/24,
                              jac);
    const double std_err = eeRelErr(norm);

    INFO("raw (eps=1/l, uncentered) EE relErr="
         << raw_err << "  std (centered, eps=1) EE relErr=" << std_err);
    // Standardized path reproduces the analytic SE kernel to the degree-24
    // Mercer floor for this spread (~1e-7); the raw path is orders worse.
    CHECK(std_err < 1e-6);
    CHECK(raw_err > 1e-3);
}

TEST_CASE("StableBasisND: randomized range finder matches deterministic SVD",
          "[hssvd][randomized]")
{
    // HMT randomized range finder must reproduce the dense BDCSVD factor: same
    // training kernel K = Psi diag(Sr^2) Psi^T and same noisy-GP alpha, to the
    // truncation tolerance, WITHOUT forming A A^T (cond(Psi) stays O(1)).
    const int d = 3, n = 24;  // nobs = n*(1+d) = 96
    std::mt19937 rng(11);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd X(n, d);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < d; ++k)
            X(i, k) = nd(rng);
    const std::vector<Eigen::MatrixXd> jac(n, Eigen::MatrixXd::Identity(d, d));
    const Eigen::VectorXd eps = Eigen::VectorXd::Constant(d, 1.0);
    const double magn = 1.7;
    Eigen::VectorXd y(n * (1 + d));
    for (Eigen::Index i = 0; i < y.size(); ++i)
        y(i) = nd(rng);
    const double sigma2 = 1e-7;

    gpr::StableBasisND det;
    det.factorizeGPCartesian(X, eps, 1.0, magn, 24, jac, true, 1e-13,
                             /*sketch_size=*/0);
    gpr::StableBasisND rnd;
    rnd.factorizeGPCartesian(X, eps, 1.0, magn, 24, jac, true, 1e-13,
                             /*sketch_size=*/64, /*n_power_iter=*/2);

    const double kerr =
        (rnd.reconstructKernel(false) - det.reconstructKernel(false)).norm() /
        (det.reconstructKernel(false).norm() + 1e-300);
    const Eigen::VectorXd ad = det.solveNoisy(y, sigma2);
    const double aerr = (rnd.solveNoisy(y, sigma2) - ad).cwiseAbs().maxCoeff() /
                        (ad.norm() + 1e-300);

    INFO("rank det=" << det.rank() << " rand=" << rnd.rank()
                     << " cond(Psi_rand)=" << rnd.conditionNumber()
                     << " relErr(K)=" << kerr << " relErr(alpha)=" << aerr);
    CHECK(kerr < 1e-8);
    CHECK(aerr < 1e-7);
    CHECK(rnd.conditionNumber() < 10.0);  // no Gram squaring
}

TEST_CASE("StableBasisND: standardChop matches the Aurentz-Trefethen reference",
          "[hssvd][chop]")
{
    // Aurentz-Trefethen reference example (doi:10.1145/2998442):
    // coeffs = 10.^-(1:50) chops at 18 with machine-epsilon tolerance. Short
    // sequences (< 17) are never chopped. A geometric decay resolves at a
    // tol-dependent cutoff.
    Eigen::VectorXd geom(50);
    for (int i = 0; i < 50; ++i)
        geom(i) = std::pow(10.0, -(i + 1));
    const double eps_mach = std::numeric_limits<double>::epsilon();
    CHECK(gpr::StableBasisND::standardChop(geom, eps_mach) == 18);

    Eigen::VectorXd shortseq(10);
    for (int i = 0; i < 10; ++i)
        shortseq(i) = std::pow(10.0, -(i + 1));
    CHECK(gpr::StableBasisND::standardChop(shortseq, eps_mach) == 10);  // n<17

    // A looser tol chops earlier.
    CHECK(gpr::StableBasisND::standardChop(geom, 1e-6) <
          gpr::StableBasisND::standardChop(geom, eps_mach));
}

TEST_CASE("StableBasisND: autoMaxDegree adapts the Mercer degree to eps",
          "[hssvd][chop]")
{
    // Smaller eps -> faster Mercer decay (smaller r) -> fewer degrees needed to
    // resolve the kernel to a target tolerance. autoMaxDegree must be monotone
    // nondecreasing in eps and bounded by the cap.
    const int d = 3;
    const int deg_small = gpr::StableBasisND::autoMaxDegree(
        Eigen::VectorXd::Constant(d, 0.2), 1.0, d, 1e-6);
    const int deg_unit = gpr::StableBasisND::autoMaxDegree(
        Eigen::VectorXd::Constant(d, 1.0), 1.0, d, 1e-6);
    INFO("autoMaxDegree eps=0.2 -> " << deg_small << ", eps=1.0 -> "
                                     << deg_unit);
    CHECK(deg_small >= 1);
    CHECK(deg_unit >= deg_small);  // larger eps needs at least as many degrees
    CHECK(deg_unit <= 40);         // capped
}

TEST_CASE(
    "StableBasisND: autoMaxDegree uses standardChop before the search cap",
    "[hssvd][chop]")
{
    const Eigen::VectorXd eps = Eigen::VectorXd::Constant(3, 1.0);
    const int degree = gpr::StableBasisND::autoMaxDegree(
        eps, 1.0, /*dim=*/3, /*target_tol=*/1.0e-6, /*max_degree_cap=*/80);

    CHECK(degree == 33);
}

TEST_CASE(
    "StableBasisND: affine span projection preserves high-dimensional "
    "Gaussian cross-covariance",
    "[hssvd][affine]")
{
    Eigen::MatrixXd B(5, 2);
    B << 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
    Eigen::RowVectorXd mean(5);
    mean << 0.7, -0.2, 0.4, 0.1, -0.3;
    Eigen::MatrixXd U(4, 2);
    U << -1.0, -0.2, 0.0, 0.3, 0.8, -0.5, 1.3, 0.9;
    Eigen::MatrixXd X = U * B.transpose();
    X.rowwise() += mean;
    const Eigen::MatrixXd centered = X.rowwise() - X.colwise().mean();

    const Eigen::MatrixXd basis = gpr::StableBasisND::affineSpanBasis(centered);
    REQUIRE(basis.cols() == 2);
    CHECK((basis.transpose() * basis - Eigen::MatrixXd::Identity(2, 2)).norm() <
          1e-12);

    Eigen::MatrixXd coords;
    Eigen::MatrixXd residuals;
    gpr::StableBasisND::projectToAffineSpan(centered, basis, coords, residuals);
    CHECK(residuals.norm() < 1e-12);

    Eigen::RowVectorXd query =
        mean + 0.25 * B.col(0).transpose() - 0.6 * B.col(1).transpose();
    query(2) += 0.7;  // orthogonal to the training affine span
    Eigen::MatrixXd qcenter(1, 5);
    qcenter.row(0) = query - X.colwise().mean();
    Eigen::MatrixXd qcoords;
    Eigen::MatrixXd qresiduals;
    gpr::StableBasisND::projectToAffineSpan(qcenter, basis, qcoords,
                                            qresiduals);

    const double residual_scale = std::exp(-qresiduals.row(0).squaredNorm());
    for (Eigen::Index i = 0; i < centered.rows(); ++i) {
        const double full =
            std::exp(-(qcenter.row(0) - centered.row(i)).squaredNorm());
        const double projected =
            residual_scale *
            std::exp(-(qcoords.row(0) - coords.row(i)).squaredNorm());
        CHECK(projected == Catch::Approx(full).margin(1e-12));
    }
}

TEST_CASE("StableBasisND: affine span projection preserves descriptor gradient",
          "[hssvd][affine]")
{
    Eigen::MatrixXd B(4, 2);
    B << 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0;
    Eigen::MatrixXd U(3, 2);
    U << -0.4, 0.2, 0.3, 0.6, 1.1, -0.5;
    Eigen::MatrixXd X = U * B.transpose();
    const Eigen::MatrixXd centered = X.rowwise() - X.colwise().mean();
    const Eigen::MatrixXd basis = gpr::StableBasisND::affineSpanBasis(centered);

    Eigen::MatrixXd coords;
    Eigen::MatrixXd residuals;
    gpr::StableBasisND::projectToAffineSpan(centered, basis, coords, residuals);
    REQUIRE(residuals.norm() < 1e-12);

    Eigen::MatrixXd qcenter(1, 4);
    qcenter << 0.2, -0.1, 0.35, -0.25;
    Eigen::MatrixXd qcoords;
    Eigen::MatrixXd qresiduals;
    gpr::StableBasisND::projectToAffineSpan(qcenter, basis, qcoords,
                                            qresiduals);

    Eigen::VectorXd weights(3);
    weights << 0.8, -0.3, 0.5;
    double mu_sub = 0.0;
    Eigen::RowVectorXd grad_sub = Eigen::RowVectorXd::Zero(basis.cols());
    Eigen::RowVectorXd grad_full_direct = Eigen::RowVectorXd::Zero(4);
    for (Eigen::Index i = 0; i < centered.rows(); ++i) {
        const Eigen::RowVectorXd du = qcoords.row(0) - coords.row(i);
        const double ku = std::exp(-du.squaredNorm());
        mu_sub += weights(i) * ku;
        grad_sub += weights(i) * (-2.0 * du * ku);

        const Eigen::RowVectorXd dq = qcenter.row(0) - centered.row(i);
        const double kfull = std::exp(-dq.squaredNorm());
        grad_full_direct += weights(i) * (-2.0 * dq * kfull);
    }

    const double residual_scale = std::exp(-qresiduals.row(0).squaredNorm());
    const Eigen::RowVectorXd grad_full_projected =
        residual_scale *
        (grad_sub * basis.transpose() - 2.0 * mu_sub * qresiduals.row(0));

    CHECK((grad_full_projected - grad_full_direct).norm() < 1e-12);
}

TEST_CASE(
    "StableBasisND: affine HS-SVD preserves high-dimensional derivative "
    "kernel",
    "[hssvd][affine]")
{
    Eigen::VectorXd bvec(4);
    bvec << 1.0, -2.0, 0.5, 1.5;
    bvec.normalize();
    Eigen::VectorXd u(5);
    u << -1.1, -0.4, 0.2, 0.8, 1.4;
    Eigen::MatrixXd X(u.size(), bvec.size());
    for (Eigen::Index i = 0; i < u.size(); ++i)
        X.row(i) = u(i) * bvec.transpose();
    const Eigen::MatrixXd centered = X.rowwise() - X.colwise().mean();

    std::vector<Eigen::MatrixXd> jac(static_cast<std::size_t>(X.rows()));
    for (Eigen::Index i = 0; i < X.rows(); ++i) {
        Eigen::MatrixXd J(4, 2);
        J << 0.4 + 0.1 * i, -0.2, 0.3, 0.7 - 0.05 * i, -0.6 + 0.02 * i, 0.5,
            0.2, -0.4 - 0.03 * i;
        jac[static_cast<std::size_t>(i)] = J;
    }

    const Eigen::MatrixXd basis = gpr::StableBasisND::affineSpanBasis(centered);
    REQUIRE(basis.cols() == 1);
    Eigen::MatrixXd coords;
    Eigen::MatrixXd residuals;
    gpr::StableBasisND::projectToAffineSpan(centered, basis, coords, residuals);
    REQUIRE(residuals.norm() < 1e-12);

    std::vector<Eigen::MatrixXd> jac_tangent(jac.size()),
        jac_normal(jac.size());
    for (std::size_t i = 0; i < jac.size(); ++i) {
        jac_tangent[i] = basis.transpose() * jac[i];
        jac_normal[i] = jac[i] - basis * jac_tangent[i];
    }

    const double magn = 1.3;
    gpr::StableBasisND sb;
    sb.factorizeGPCartesianAffine(
        coords, Eigen::VectorXd::Constant(basis.cols(), 1.0), ALPHA, magn,
        /*max_degree=*/24, jac_tangent, jac_normal,
        /*component_major=*/false, /*sv_rtol=*/1e-13, /*sketch_size=*/0,
        /*n_power_iter=*/2, /*mode_prune_rtol=*/1e-13);

    const Eigen::MatrixXd Kref =
        directKernelCartesian(centered, jac, magn, /*component_major=*/false);
    const double kerr =
        (sb.reconstructKernel(false) - Kref).norm() / (Kref.norm() + 1e-300);
    INFO("affine derivative kernel relErr=" << kerr << " rank=" << sb.rank()
                                            << " basis=" << sb.numBasis());
    CHECK(kerr < 1e-8);

    Eigen::MatrixXd Xq(2, 4);
    Xq << 0.25, -0.1, 0.35, -0.2, 1.0, -1.8, 0.9, 1.2;
    Xq = Xq.rowwise() - X.colwise().mean();
    Eigen::MatrixXd Uq, Rq;
    gpr::StableBasisND::projectToAffineSpan(Xq, basis, Uq, Rq);

    const double sigma2 = 1e-6;
    Eigen::VectorXd y(Kref.rows());
    for (Eigen::Index i = 0; i < y.size(); ++i)
        y(i) = std::sin(0.37 * static_cast<double>(i + 1));
    Eigen::MatrixXd Kreg = Kref;
    Kreg.diagonal().array() += sigma2;
    const Eigen::VectorXd alpha_ref = Kreg.ldlt().solve(y);
    const Eigen::VectorXd p = sb.posteriorMeanReducedCoeffs(y, sigma2);

    const Eigen::MatrixXd Ks = kstarEnergyCartesian(Xq, centered, jac, magn,
                                                    /*component_major=*/false);
    const Eigen::VectorXd mu_ref = Ks * alpha_ref;
    const Eigen::VectorXd mu = sb.predictEnergyAffine(Uq, Rq, p);
    const Eigen::MatrixXd grad_ref = directDescriptorGradientCartesian(
        Xq, centered, jac, alpha_ref, magn, /*component_major=*/false);
    const Eigen::MatrixXd grad = sb.predictGradientAffine(Uq, Rq, basis, p);
    const Eigen::MatrixXd KinvKs = Kreg.ldlt().solve(Ks.transpose());
    Eigen::VectorXd var_ref(Xq.rows());
    for (Eigen::Index i = 0; i < Xq.rows(); ++i)
        var_ref(i) = magn - Ks.row(i).dot(KinvKs.col(i));
    const Eigen::VectorXd var =
        sb.posteriorVarianceEnergyAffine(Uq, Rq, sigma2);

    CHECK((mu - mu_ref).cwiseAbs().maxCoeff() < 1e-7);
    CHECK((grad - grad_ref).cwiseAbs().maxCoeff() < 1e-7);
    CHECK((var - var_ref).cwiseAbs().maxCoeff() < 1e-7);
}

TEST_CASE("StableBasisND: affine mean Hessian-vector matches direct kernel",
          "[hssvd][affine][hessian]")
{
    Eigen::VectorXd bvec(4);
    bvec << 1.0, -0.6, 0.4, 0.2;
    bvec.normalize();
    Eigen::VectorXd u(5);
    u << -1.1, -0.4, 0.2, 0.8, 1.4;
    Eigen::MatrixXd X(u.size(), bvec.size());
    for (Eigen::Index i = 0; i < u.size(); ++i)
        X.row(i) = u(i) * bvec.transpose();
    const Eigen::MatrixXd centered = X.rowwise() - X.colwise().mean();

    std::vector<Eigen::MatrixXd> jac(static_cast<std::size_t>(X.rows()));
    for (Eigen::Index i = 0; i < X.rows(); ++i) {
        Eigen::MatrixXd J(4, 2);
        J << 0.4 + 0.1 * i, -0.2, 0.3, 0.7 - 0.05 * i, -0.6 + 0.02 * i, 0.5,
            0.2, -0.4 - 0.03 * i;
        jac[static_cast<std::size_t>(i)] = J;
    }

    const Eigen::MatrixXd basis = gpr::StableBasisND::affineSpanBasis(centered);
    REQUIRE(basis.cols() == 1);
    Eigen::MatrixXd coords;
    Eigen::MatrixXd residuals;
    gpr::StableBasisND::projectToAffineSpan(centered, basis, coords, residuals);
    REQUIRE(residuals.norm() < 1e-12);

    std::vector<Eigen::MatrixXd> jac_tangent(jac.size()),
        jac_normal(jac.size());
    for (std::size_t i = 0; i < jac.size(); ++i) {
        jac_tangent[i] = basis.transpose() * jac[i];
        jac_normal[i] = jac[i] - basis * jac_tangent[i];
    }

    const double magn = 1.3;
    gpr::StableBasisND sb;
    sb.factorizeGPCartesianAffine(
        coords, Eigen::VectorXd::Constant(basis.cols(), 1.0), ALPHA, magn,
        /*max_degree=*/24, jac_tangent, jac_normal,
        /*component_major=*/false, /*sv_rtol=*/1e-13, /*sketch_size=*/0,
        /*n_power_iter=*/2, /*mode_prune_rtol=*/1e-13);

    const Eigen::MatrixXd Kref =
        directKernelCartesian(centered, jac, magn, /*component_major=*/false);
    const double sigma2 = 1e-6;
    Eigen::VectorXd y(Kref.rows());
    for (Eigen::Index i = 0; i < y.size(); ++i)
        y(i) = std::sin(0.37 * static_cast<double>(i + 1));
    Eigen::MatrixXd Kreg = Kref;
    Kreg.diagonal().array() += sigma2;
    const Eigen::VectorXd alpha_ref = Kreg.ldlt().solve(y);
    const Eigen::VectorXd p = sb.posteriorMeanReducedCoeffs(y, sigma2);

    Eigen::MatrixXd Xq(2, 4);
    Xq << 0.25, -0.1, 0.35, -0.2, 1.0, -1.8, 0.9, 1.2;
    Xq = Xq.rowwise() - X.colwise().mean();
    Eigen::MatrixXd directions(2, 4);
    directions << 0.2, -0.3, 0.5, -0.4, -0.7, 0.1, 0.35, 0.6;

    Eigen::MatrixXd Uq;
    Eigen::MatrixXd Rq;
    gpr::StableBasisND::projectToAffineSpan(Xq, basis, Uq, Rq);
    const Eigen::MatrixXd tangent_directions = directions * basis;
    const Eigen::MatrixXd residual_directions =
        directions - tangent_directions * basis.transpose();

    const Eigen::MatrixXd hv = sb.predictGradientHessianVectorAffine(
        Uq, Rq, basis, tangent_directions, residual_directions, p);
    const Eigen::MatrixXd hv_ref = directDescriptorHessianVectorCartesian(
        Xq, centered, jac, alpha_ref, magn, /*component_major=*/false,
        directions);

    CHECK((hv - hv_ref).cwiseAbs().maxCoeff() < 1e-6);
}

TEST_CASE("StableBasisND: Mercer mode pruning matches the full build",
          "[hssvd][prune]")
{
    // Pruning graded modes whose sqrt(lambda) is below the SVD tail must not
    // change the retained kernel K = Psi diag(Sr^2) Psi^T or the noisy-GP
    // alpha, while dropping the numerically negligible columns (numBasis
    // shrinks). This is the Karhunen-Loeve truncation up front instead of
    // inside the SVD.
    const int d = 3, n = 24;
    std::mt19937 rng(11);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd X(n, d);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < d; ++k)
            X(i, k) = nd(rng);
    const std::vector<Eigen::MatrixXd> jac(n, Eigen::MatrixXd::Identity(d, d));
    // eps = 0.25 makes the Mercer sqrt(lambda) decay (~0.236^deg) cross the
    // 1e-13 floor within degree 24, so the prune actually fires. (At eps=1 the
    // decay only reaches ~7e-6 and nothing is below the floor: the prune is
    // then a correctness-preserving no-op, which the kernel/alpha checks below
    // still hold for; the shrink check requires a regime where it bites.)
    const Eigen::VectorXd eps = Eigen::VectorXd::Constant(d, 0.25);
    const double magn = 1.7;
    Eigen::VectorXd y(n * (1 + d));
    for (Eigen::Index i = 0; i < y.size(); ++i)
        y(i) = nd(rng);
    const double sigma2 = 1e-7;

    gpr::StableBasisND full;
    full.factorizeGPCartesian(X, eps, 1.0, magn, 24, jac, true, 1e-13,
                              /*sketch_size=*/0, /*n_power_iter=*/2,
                              /*mode_prune_rtol=*/0.0);
    gpr::StableBasisND pruned;
    pruned.factorizeGPCartesian(X, eps, 1.0, magn, 24, jac, true, 1e-13,
                                /*sketch_size=*/0, /*n_power_iter=*/2,
                                /*mode_prune_rtol=*/1e-13);

    const double kerr =
        (pruned.reconstructKernel(false) - full.reconstructKernel(false))
            .norm() /
        (full.reconstructKernel(false).norm() + 1e-300);
    const Eigen::VectorXd af = full.solveNoisy(y, sigma2);
    const double aerr =
        (pruned.solveNoisy(y, sigma2) - af).cwiseAbs().maxCoeff() /
        (af.norm() + 1e-300);
    INFO("numBasis full=" << full.numBasis() << " pruned=" << pruned.numBasis()
                          << " rank full=" << full.rank() << " pruned="
                          << pruned.rank() << " relErr(K)=" << kerr
                          << " relErr(alpha)=" << aerr);
    CHECK(pruned.numBasis() < full.numBasis());  // modes were dropped
    CHECK(pruned.rank() == full.rank());         // retained rank unchanged
    CHECK(kerr < 1e-8);
    CHECK(aerr < 1e-7);
}

TEST_CASE(
    "StableBasisND: graded tensor mode count rejects impossible expansions",
    "[hssvd][prune]")
{
    const Eigen::Index matrix_index_limit = std::numeric_limits<int>::max();

    CHECK_FALSE(gpr::StableBasisND::gradedModeCountExceedsLimit(
        /*dim=*/3, /*max_degree=*/24, matrix_index_limit));
    CHECK(gpr::StableBasisND::gradedModeCountExceedsLimit(
        /*dim=*/91, /*max_degree=*/24, matrix_index_limit));
}

TEST_CASE("StableBasisND: degree cap respects augmented affine mode budget",
          "[hssvd][affine]")
{
    CHECK(gpr::StableBasisND::capMaxDegreeByModeCount(
              /*dim=*/4, /*requested_degree=*/33, /*mode_limit=*/89) == 4);
    CHECK(gpr::StableBasisND::capMaxDegreeByModeCount(
              /*dim=*/3, /*requested_degree=*/33, /*mode_limit=*/84) == 6);
    CHECK(gpr::StableBasisND::capMaxDegreeByModeCount(
              /*dim=*/2, /*requested_degree=*/33, /*mode_limit=*/595) == 33);
    CHECK(gpr::StableBasisND::capMaxDegreeByModeCount(
              /*dim=*/31, /*requested_degree=*/33, /*mode_limit=*/1419) == 2);
}

TEST_CASE("StableBasisND: affine randomized SVD matches deterministic solve",
          "[hssvd][affine][randomized]")
{
    Eigen::MatrixXd X(5, 4);
    X << -1.0, 0.2, 0.1, -0.4, -0.4, 0.1, 0.3, -0.2, 0.2, 0.0, 0.5, 0.1, 0.7,
        -0.1, 0.7, 0.2, 1.1, -0.2, 0.9, 0.5;
    const Eigen::MatrixXd centered = X.rowwise() - X.colwise().mean();
    const Eigen::MatrixXd basis = gpr::StableBasisND::affineSpanBasis(centered);
    Eigen::MatrixXd coords;
    Eigen::MatrixXd residuals;
    gpr::StableBasisND::projectToAffineSpan(centered, basis, coords, residuals);

    std::vector<Eigen::MatrixXd> jac(X.rows());
    for (Eigen::Index i = 0; i < X.rows(); ++i) {
        jac[static_cast<std::size_t>(i)].resize(4, 3);
        jac[static_cast<std::size_t>(i)] << 0.2 + 0.03 * i, -0.1, 0.4, -0.3,
            0.5 + 0.02 * i, 0.1, 0.6, -0.2, -0.4 + 0.01 * i, -0.1, 0.3,
            0.2 + 0.04 * i;
    }
    std::vector<Eigen::MatrixXd> jac_tangent(jac.size()),
        jac_normal(jac.size());
    for (std::size_t i = 0; i < jac.size(); ++i) {
        jac_tangent[i] = basis.transpose() * jac[i];
        jac_normal[i] = jac[i] - basis * jac_tangent[i];
    }

    gpr::StableBasisND det;
    det.factorizeGPCartesianAffine(
        coords, Eigen::VectorXd::Constant(basis.cols(), 1.0), ALPHA,
        /*overall_scale=*/1.4, /*max_degree=*/4, jac_tangent, jac_normal,
        /*component_major=*/false, /*sv_rtol=*/1e-13, /*sketch_size=*/0,
        /*n_power_iter=*/2, /*mode_prune_rtol=*/1e-13);

    gpr::StableBasisND rnd;
    rnd.factorizeGPCartesianAffine(
        coords, Eigen::VectorXd::Constant(basis.cols(), 1.0), ALPHA,
        /*overall_scale=*/1.4, /*max_degree=*/4, jac_tangent, jac_normal,
        /*component_major=*/false, /*sv_rtol=*/1e-13, /*sketch_size=*/4,
        /*n_power_iter=*/2, /*mode_prune_rtol=*/1e-13);

    Eigen::VectorXd y(det.numObs());
    for (Eigen::Index i = 0; i < y.size(); ++i)
        y(i) = std::cos(0.21 * static_cast<double>(i + 1));
    const double sigma2 = 1e-6;
    const Eigen::VectorXd alpha_det = det.solveNoisy(y, sigma2);
    const Eigen::VectorXd alpha_rnd = rnd.solveNoisy(y, sigma2);
    const double rel =
        (alpha_rnd - alpha_det).norm() / (alpha_det.norm() + 1e-300);
    INFO("det rank=" << det.rank() << " rnd rank=" << rnd.rank()
                     << " rel=" << rel);
    CHECK(rnd.rank() == det.rank());
    CHECK(rel < 1e-8);
}

TEST_CASE("StableBasisND: kernel eigenspace gives HS-SVD prediction weights",
          "[hssvd][dual]")
{
    std::mt19937 rng(7);
    const Eigen::MatrixXd X = jitteredGrid(3, -1.2, 1.1, 0.05, rng);
    const int M = static_cast<int>(X.rows());
    Eigen::VectorXd f;
    Eigen::MatrixXd g;
    target(X, f, g);
    Eigen::VectorXd y(M * (1 + DIM));
    y.head(M) = f;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < DIM; ++j)
            y(M + i * DIM + j) = g(i, j);

    const Eigen::MatrixXd K = directKernelFull(X);
    const double sigma2 = 1e-5;
    Eigen::MatrixXd Kreg = K;
    Kreg.diagonal().array() += sigma2;
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(Kreg);
    const Eigen::VectorXd alpha_ref = ldlt.solve(y);
    const Eigen::VectorXd mu_ref = K * alpha_ref;

    gpr::StableBasisND sb;
    sb.factorizeKernel(K, /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0);
    const Eigen::VectorXd alpha = sb.solveNoisy(y, sigma2);
    const Eigen::VectorXd p = sb.posteriorMeanReducedCoeffs(y, sigma2);
    const Eigen::VectorXd stable_weights =
        sb.leftSingularVectors() *
        (p.array() / sb.singularValues().array().square()).matrix();
    const Eigen::VectorXd mu = K * stable_weights;

    const double alpha_err = (alpha - alpha_ref).cwiseAbs().maxCoeff();
    const double mu_err = (mu - mu_ref).cwiseAbs().maxCoeff();
    INFO("rank=" << sb.rank() << " cond(Psi)=" << sb.conditionNumber()
                 << " alpha_err=" << alpha_err << " mu_err=" << mu_err);
    CHECK(sb.conditionNumber() == Catch::Approx(1.0).margin(1e-10));
    CHECK(alpha_err < 1e-7);
    CHECK(mu_err < 1e-8);
}

TEST_CASE("StableBasisND: full-rank inverse avoids amplified projector error",
          "[hssvd][dual][noise]")
{
    constexpr Eigen::Index n = 67;
    Eigen::MatrixXd features(n, 11);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < features.cols(); ++j)
            features(i, j) = std::sin(0.13 * i + 0.17 * j) +
                             0.2 * std::cos(0.03 * i * (j + 1));
    Eigen::MatrixXd K = features * features.transpose() / features.cols();
    K.diagonal().array() += 0.4;
    gpr::StableBasisND basis;
    basis.factorizeKernel(K, 1e-13, 0.0);
    REQUIRE(basis.rank() == n);

    constexpr double noise = 1e-10;
    Eigen::MatrixXd noisy = K;
    noisy.diagonal().array() += noise;
    const Eigen::LDLT<Eigen::MatrixXd> factor(noisy);
    const Eigen::VectorXd y = Eigen::VectorXd::LinSpaced(n, -1.0, 1.0);
    const Eigen::VectorXd solved = basis.solveNoisy(y, noise);
    const auto weights = basis.noisyPosteriorWeights(y, noise);
    CHECK((noisy * solved - y).norm() / y.norm() < 1e-11);
    CHECK((noisy * weights.alpha - y).norm() / y.norm() < 1e-11);

    const Eigen::MatrixXd inverse =
        factor.solve(Eigen::MatrixXd::Identity(n, n));
    CHECK((basis.noisyInverseDiagonal(noise) - inverse.diagonal())
              .cwiseAbs()
              .maxCoeff() < 1e-11);
    Eigen::VectorXi rows(3);
    rows << 0, n / 2, n - 1;
    const Eigen::VectorXd entries =
        basis.noisyInverseDiagonalEntries(rows, noise);
    for (Eigen::Index i = 0; i < rows.size(); ++i)
        CHECK(std::abs(entries(i) - inverse(rows(i), rows(i))) < 1e-11);
    const Eigen::MatrixXd derivative =
        K / 3.0 + Eigen::MatrixXd::Identity(n, n);
    const Eigen::VectorXd sandwich =
        (inverse * derivative * inverse).diagonal();
    CHECK((basis.noisyInverseSandwichDiagonal(derivative, noise) - sandwich)
              .cwiseAbs()
              .maxCoeff() < 1e-10);
}

TEST_CASE("StableBasisND: full-rank grouped prediction matches conditioning",
          "[hssvd][dual][noise][blockloo]")
{
    constexpr Eigen::Index n = 13;
    Eigen::MatrixXd features(n, 5);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < features.cols(); ++j)
            features(i, j) = std::sin(0.19 * i + 0.27 * j) +
                             0.3 * std::cos(0.07 * i * (j + 1));
    Eigen::MatrixXd kernel = features * features.transpose() / features.cols();
    kernel.diagonal().array() += 0.4;
    constexpr double noise = 1e-10;
    const Eigen::VectorXd y = Eigen::VectorXd::LinSpaced(n, -1.0, 1.0);
    const std::vector<std::vector<Eigen::Index>> groups = {
        {0, 1, 2, 3}, {4, 5, 6, 7}, {8, 9, 10, 11, 12}};
    const Eigen::MatrixXd direction =
        kernel / 7.0 + 0.2 * Eigen::MatrixXd::Identity(n, n);
    auto conditional_score = [&](const Eigen::MatrixXd& covariance) {
        double score = 0.0;
        for (const auto& held: groups) {
            std::vector<Eigen::Index> kept;
            for (Eigen::Index i = 0; i < n; ++i)
                if (std::find(held.begin(), held.end(), i) == held.end())
                    kept.push_back(i);
            const Eigen::MatrixXd cross = covariance(held, kept);
            const Eigen::MatrixXd observed = covariance(kept, kept);
            const Eigen::LDLT<Eigen::MatrixXd> factor(observed);
            const Eigen::VectorXd residual =
                y(held) - cross * factor.solve(y(kept));
            const Eigen::MatrixXd conditional =
                covariance(held, held) -
                cross * factor.solve(cross.transpose());
            const Eigen::LDLT<Eigen::MatrixXd> conditional_factor(conditional);
            score += 0.5 * (held.size() * std::log(2.0 * std::acos(-1.0)) +
                            conditional_factor.vectorD().array().log().sum() +
                            residual.dot(conditional_factor.solve(residual)));
        }
        return score;
    };
    Eigen::MatrixXd noisy = kernel;
    noisy.diagonal().array() += noise;
    const Eigen::LDLT<Eigen::MatrixXd> factor(noisy);
    const Eigen::MatrixXd inverse =
        factor.solve(Eigen::MatrixXd::Identity(n, n));
    gpr::StableBasisND basis;
    basis.factorizeKernel(kernel, 0.0, 0.0, 0.0);
    REQUIRE(basis.rank() == n);
    CHECK((basis.noisyInverse(noise) - inverse).cwiseAbs().maxCoeff() < 1e-11);
    const double score =
        basis.leaveOneOutNegativeLogPredictiveDensityGrouped(y, noise, groups);
    CHECK(std::abs(score - conditional_score(noisy)) < 1e-6);
    constexpr double step = 1e-5;
    const double numerical = (conditional_score(noisy + step * direction) -
                              conditional_score(noisy - step * direction)) /
                             (2.0 * step);
    const double analytical =
        basis
            .leaveOneOutNegativeLogPredictiveDensityGroupedDirectionalDerivative(
                y, noise, direction, groups);
    CHECK(std::abs(analytical - numerical) < 1e-6);
}

TEST_CASE("StableBasisND: batched noisy quadratic matches column solves",
          "[hssvd][dual][variance]")
{
    constexpr Eigen::Index n = 37;
    constexpr Eigen::Index r = 9;
    constexpr Eigen::Index m = 6;
    std::mt19937 rng(41);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd Z(n, r);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < r; ++j)
            Z(i, j) = nd(rng);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(Z);
    const Eigen::MatrixXd U =
        qr.householderQ() * Eigen::MatrixXd::Identity(n, r);
    Eigen::VectorXd s(r);
    for (Eigen::Index i = 0; i < r; ++i)
        s(i) = std::pow(0.7, static_cast<double>(i));
    const Eigen::MatrixXd K =
        U * s.array().square().matrix().asDiagonal() * U.transpose();

    gpr::StableBasisND sb;
    sb.factorizeKernel(K, /*sv_rtol=*/1.0e-13, /*sv_abs_tol=*/0.0);

    Eigen::MatrixXd rhs(n, m);
    for (Eigen::Index i = 0; i < rhs.rows(); ++i)
        for (Eigen::Index j = 0; j < rhs.cols(); ++j)
            rhs(i, j) =
                std::sin(0.11 * static_cast<double>(i + 1)) +
                0.3 * std::cos(0.17 * static_cast<double>((i + 1) * (j + 1))) +
                0.02 * nd(rng);

    constexpr double sigma2 = 1.0e-5;
    const Eigen::VectorXd batched = sb.noisySelfQuadratic(rhs, sigma2);
    Eigen::VectorXd expected(rhs.cols());
    for (Eigen::Index j = 0; j < rhs.cols(); ++j) {
        const Eigen::VectorXd y = rhs.col(j);
        expected(j) = y.dot(sb.solveNoisy(y, sigma2));
    }

    const double scale = std::max(1.0, expected.cwiseAbs().maxCoeff());
    const double err = (batched - expected).cwiseAbs().maxCoeff();
    INFO("rank=" << sb.rank() << " cond(Psi)=" << sb.conditionNumber()
                 << " err=" << err << " scale=" << scale);
    CHECK(sb.conditionNumber() == Catch::Approx(1.0).margin(1e-10));
    CHECK(err < 1e-10 * scale);
}

TEST_CASE(
    "StableBasisND: selected inverse-diagonal entries match the full "
    "diagonal",
    "[hssvd][dual][loo]")
{
    std::mt19937 rng(13);
    const Eigen::MatrixXd X = jitteredGrid(3, -1.0, 1.2, 0.04, rng);
    const Eigen::MatrixXd K = directKernelFull(X);
    constexpr double sigma2 = 1.0e-4;

    gpr::StableBasisND sb;
    sb.factorizeKernel(K, /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0);
    const Eigen::VectorXd full = sb.noisyInverseDiagonal(sigma2);
    REQUIRE(full.size() == sb.numObs());

    // Interior, both endpoints, a repeat, and two out-of-range sentinels:
    // the callers pass unmatched channels through as negative indices.
    Eigen::VectorXi rows(6);
    rows << static_cast<int>(full.size()) / 3, 0,
        static_cast<int>(full.size()) - 1, static_cast<int>(full.size()) / 3,
        -1, static_cast<int>(full.size());
    const Eigen::VectorXd picked = sb.noisyInverseDiagonalEntries(rows, sigma2);
    REQUIRE(picked.size() == rows.size());

    const double scale = std::max(1.0, full.cwiseAbs().maxCoeff());
    for (Eigen::Index r = 0; r < rows.size(); ++r) {
        if (rows(r) < 0 || rows(r) >= full.size()) {
            CHECK(std::isnan(picked(r)));
            continue;
        }
        INFO("row=" << rows(r) << " picked=" << picked(r)
                    << " full=" << full(rows(r)));
        CHECK(std::abs(picked(r) - full(rows(r))) < 1e-12 * scale);
    }
}

TEST_CASE("StableBasisND: LOO predictive score matches dense inverse",
          "[hssvd][dual][loo]")
{
    std::mt19937 rng(13);
    const Eigen::MatrixXd X = jitteredGrid(3, -1.0, 1.2, 0.04, rng);
    const int M = static_cast<int>(X.rows());
    Eigen::VectorXd f;
    Eigen::MatrixXd g;
    target(X, f, g);
    Eigen::VectorXd y(M * (1 + DIM));
    y.head(M) = f;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < DIM; ++j)
            y(M + i * DIM + j) = g(i, j);

    const Eigen::MatrixXd K = directKernelFull(X);
    constexpr double sigma2 = 1.0e-4;
    Eigen::MatrixXd Kreg = K;
    Kreg.diagonal().array() += sigma2;
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(Kreg);
    const Eigen::MatrixXd Kinv =
        ldlt.solve(Eigen::MatrixXd::Identity(K.rows(), K.cols()));
    const Eigen::VectorXd alpha_ref = Kinv * y;
    const Eigen::VectorXd diag_ref = Kinv.diagonal();
    double loo_ref = 0.0;
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        REQUIRE(diag_ref(i) > 0.0);
        loo_ref += 0.5 * (std::log(2.0 * M_PI) - std::log(diag_ref(i)) +
                          alpha_ref(i) * alpha_ref(i) / diag_ref(i));
    }

    gpr::StableBasisND sb;
    sb.factorizeKernel(K, /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0);
    const Eigen::VectorXd diag = sb.noisyInverseDiagonal(sigma2);
    const double loo = sb.leaveOneOutNegativeLogPredictiveDensity(y, sigma2);

    const double diag_scale = std::max(1.0, diag_ref.cwiseAbs().maxCoeff());
    INFO("rank=" << sb.rank() << " cond(Psi)=" << sb.conditionNumber()
                 << " loo=" << loo << " loo_ref=" << loo_ref);
    CHECK(sb.conditionNumber() == Catch::Approx(1.0).margin(1e-10));
    CHECK((diag - diag_ref).cwiseAbs().maxCoeff() < 1e-9 * diag_scale);
    CHECK(loo == Catch::Approx(loo_ref).epsilon(1e-10));
}

TEST_CASE(
    "StableBasisND: latent training-row variance is eta2 - eta2^2 q_ii and "
    "lies in (0, eta2]",
    "[hssvd][dual][latent][force-readiness]")
{
    // Exact identity used by applyHssvdTrainingRowLatentVariance: under K_r,
    // Sigma = eta2 I - eta2^2 (K_r+eta2 I)^{-1}, so every train-row channel
    // (energy and force) is bounded by the same-frame noise eta2.
    std::mt19937 rng(11);
    const Eigen::MatrixXd X = jitteredGrid(4, -1.0, 1.0, 0.05, rng);
    const Eigen::MatrixXd K = directKernelFull(X);
    constexpr double eta2 = 1.0e-4;
    gpr::StableBasisND sb;
    sb.factorizeKernel(K, /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0);
    const Eigen::VectorXd q = sb.noisyInverseDiagonal(eta2);
    REQUIRE(q.size() == K.rows());
    for (Eigen::Index i = 0; i < q.size(); ++i) {
        REQUIRE(q(i) > 0.0);
        const double latent = eta2 - eta2 * eta2 * q(i);
        CHECK(std::isfinite(latent));
        CHECK(latent >= 0.0);
        CHECK(latent <= eta2 * (1.0 + 1e-12));
    }
}

TEST_CASE(
    "StableBasisND: deferred range check permits a latent training-row "
    "replacement",
    "[hssvd][dual][latent][variance]")
{
    // A stable range reduction can carry a non-finite training-row candidate
    // until the caller replaces that channel with the HS-SVD latent identity.
    // Checking the candidate first throws; checking after the replacement
    // returns the finite eta2 - eta2^2 q_ii value.
    constexpr double eta2 = 1.0e-4;
    const Eigen::MatrixXd kernel = Eigen::MatrixXd::Identity(2, 2);
    gpr::StableBasisND basis;
    basis.factorizeKernel(kernel, /*sv_rtol=*/0.0, /*sv_abs_tol=*/0.0);
    const Eigen::MatrixXd training_cross =
        Eigen::MatrixXd::Identity(kernel.rows(), 1);
    Eigen::VectorXd prior(1);
    prior(0) = std::numeric_limits<double>::quiet_NaN();
    const Eigen::VectorXd signal = Eigen::VectorXd::Ones(1);

    CHECK_THROWS_AS(
        basis.stableRangePosteriorDiagonal(training_cross, prior, signal, eta2),
        gpr::linalg::StableVarianceError);

    Eigen::VectorXd variance = basis.stableRangePosteriorDiagonal(
        training_cross, prior, signal, eta2, /*check_variance=*/false);
    REQUIRE(std::isnan(variance(0)));
    const double q_ii = basis.noisyInverseDiagonal(eta2)(0);
    const double latent = eta2 - eta2 * eta2 * q_ii;
    variance(0) = latent;
    REQUIRE(std::isfinite(variance(0)));
    CHECK(variance(0) == Catch::Approx(latent).margin(0.0));
}

TEST_CASE(
    "StableBasisND: variance calibration factor matches a dense LOO "
    "reference and reports c=1 on a well-specified draw vs c>>1 on an "
    "amplitude-mismatched one",
    "[hssvd][dual][loo][calibration]")
{
    // chi-square(1) population median (see StableBasisND::
    // computeVarianceCalibrationFactor): for standard normal Z, median(Z^2)
    // solves Phi(sqrt(m))=0.75, so m = Phi^-1(0.75)^2.
    constexpr double kChiSquare1Median = 0.4549364231195727;

    std::mt19937 rng(0);
    const Eigen::MatrixXd X = jitteredGrid(6, -1.8, 1.8, 0.12, rng);  // M=36

    // factorizeKernel is the EXACT eigendecomposition of K (Psi orthonormal
    // to machine precision -- unlike the Mercer/Hermite factorize() family),
    // so sb's internal solveNoisy/noisyInverseDiagonal operate on precisely
    // this K and match a dense reference to ~1e-10, not just approximately.
    const Eigen::MatrixXd K = directKernelFull(X);
    gpr::StableBasisND sb;
    sb.factorizeKernel(K, /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0);
    REQUIRE(sb.conditionNumber() == Catch::Approx(1.0).margin(1e-10));

    constexpr double sigma2 = 1.0e-4;
    // Build the dense reference from sb's OWN truncated/floored operator
    // (reconstructKernel(true) = Psi diag(S_r^2) Psi^T, conditionFlooredNoise
    // = the sigma2 solveNoisy/noisyInverseDiagonal actually use), not the raw
    // K/sigma2: this keeps the reference exact even if this fixture's rank is
    // truncated or its noise floor is active, neither of which this test
    // needs to determine ahead of time.
    const Eigen::MatrixXd K_eff = sb.reconstructKernel(/*truncated=*/true);
    const double sigma2_eff = sb.conditionFlooredNoise(sigma2);
    REQUIRE(K_eff.rows() == K.rows());
    Eigen::MatrixXd Kreg = K_eff;
    Kreg.diagonal().array() += sigma2_eff;
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(Kreg);
    const Eigen::MatrixXd Kinv =
        ldlt.solve(Eigen::MatrixXd::Identity(K.rows(), K.cols()));
    const Eigen::VectorXd q_ref = Kinv.diagonal();

    // A genuine draw from the model's own prior N(0, K+sigma2 I): this is
    // the well-specified case the calibration factor should leave alone.
    const Eigen::LLT<Eigen::MatrixXd> llt(Kreg);
    REQUIRE(llt.info() == Eigen::Success);
    const Eigen::MatrixXd Lchol = llt.matrixL();
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::VectorXd z(K.rows());
    for (Eigen::Index i = 0; i < z.size(); ++i)
        z(i) = nd(rng);
    const Eigen::VectorXd y1 = Lchol * z;

    // Returns {median(z_i^2), max(1, median/kChiSquare1Median)}: the raw
    // statistic is exposed too so the exact scale-by-100 algebra below does
    // not depend on whether either side happened to hit the c>=1 floor.
    auto referenceMedianAndFactor =
        [&](const Eigen::VectorXd& y) -> std::pair<double, double> {
        const Eigen::VectorXd alpha_ref = Kinv * y;
        std::vector<double> z2(static_cast<std::size_t>(y.size()));
        for (Eigen::Index i = 0; i < y.size(); ++i)
            z2[static_cast<std::size_t>(i)] =
                alpha_ref(i) * alpha_ref(i) / q_ref(i);
        std::sort(z2.begin(), z2.end());
        const std::size_t n = z2.size();
        const double median_z2 =
            (n % 2 == 1) ? z2[n / 2] : 0.5 * (z2[n / 2 - 1] + z2[n / 2]);
        return {median_z2, std::max(1.0, median_z2 / kChiSquare1Median)};
    };

    const auto [median1_ref, c1_ref] = referenceMedianAndFactor(y1);
    const double c1 = sb.computeVarianceCalibrationFactor(y1, sigma2);

    // "Reported variance" proxy: the LOO predictive variance 1/q_i at each
    // training row (exactly what the calibration factor multiplies at the
    // GaussianProcessRegression variance call sites use this affine result.
    // in gpr/ml/gp/Decompose.cpp). Independent of y (vanilla GP variance
    // never depends on the targets), so it is the SAME baseline in both
    // SECTIONs below.
    const Eigen::VectorXd q = sb.noisyInverseDiagonal(sigma2);
    REQUIRE(q.size() == K.rows());
    Eigen::VectorXd v(q.size());
    for (Eigen::Index i = 0; i < q.size(); ++i) {
        REQUIRE(q(i) > 0.0);
        v(i) = 1.0 / q(i);
    }

    SECTION("well-specified draw: c close to 1, reported variance modest")
    {
        INFO("c1=" << c1 << " c1_ref=" << c1_ref);
        CHECK(c1 == Catch::Approx(c1_ref).epsilon(1e-8));
        CHECK(c1 >= 1.0);
        // Empirically (80 independent well-specified draws on this exact
        // fixture) c never exceeded ~2.0; 3.0 leaves comfortable margin
        // while still ruling out the amplitude-mismatch blowup below.
        CHECK(c1 < 3.0);
        const Eigen::VectorXd v_reported = v * c1;
        CHECK((v_reported - v).cwiseAbs().maxCoeff() <=
              (c1 - 1.0) * v.maxCoeff() + 1e-12);
    }

    SECTION("targets scaled 10x above what the fixed basis explains: c >> 1")
    {
        // Same basis (same fitted amplitude/kernel) as the well-specified
        // SECTION, but the target is 10x too large for it -- the Baker21
        // defect this factor exists to catch. alpha=(K+sigma2 I)^-1 y is
        // linear in y and q does not depend on y at all, so z_i^2 scales by
        // EXACTLY 10^2=100 and, once c1_ref is not floored, c should too.
        const Eigen::VectorXd y2 = 10.0 * y1;
        const auto [median2_ref, c2_ref] = referenceMedianAndFactor(y2);
        const double c2 = sb.computeVarianceCalibrationFactor(y2, sigma2);

        INFO("c2=" << c2 << " c2_ref=" << c2_ref << " c1_ref=" << c1_ref
                   << " median1=" << median1_ref << " median2=" << median2_ref);
        CHECK(c2 == Catch::Approx(c2_ref).epsilon(1e-8));
        // Exact, unconditional (no dependence on the c>=1 floor on either
        // side): alpha is linear in y and q does not depend on y at all, so
        // the median of alpha_i^2/q_i scales by exactly 10^2.
        CHECK(median2_ref == Catch::Approx(100.0 * median1_ref).epsilon(1e-8));
        CHECK(c2 > 20.0);  // c1_ref never dropped below ~0.55 in 300 trials

        // "REPORTED variance scales by c": for the SAME query points and
        // basis, the reported variance ratio between the two miscalibration
        // regimes is exactly the ratio of their calibration factors.
        const Eigen::VectorXd v_reported_1 = v * c1;
        const Eigen::VectorXd v_reported_2 = v * c2;
        const double ratio = c2 / c1;
        for (Eigen::Index i = 0; i < v.size(); ++i) {
            if (v_reported_1(i) <= 0.0) continue;
            CHECK(v_reported_2(i) / v_reported_1(i) ==
                  Catch::Approx(ratio).epsilon(1e-8));
        }
    }
}

TEST_CASE("StableBasisND: variance calibration factor guard rails",
          "[hssvd][dual][loo][calibration]")
{
    SECTION("single training row leaves c = 1")
    {
        gpr::StableBasisND sb;
        Eigen::MatrixXd K1(1, 1);
        K1(0, 0) = 1.0;
        sb.factorizeKernel(K1, /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0);
        REQUIRE(sb.rank() == 1);

        Eigen::VectorXd y1(1);
        y1(0) = 123.4;  // any value: y.size() < 2 short-circuits to c=1
        CHECK(sb.computeVarianceCalibrationFactor(y1, 1.0e-4) == 1.0);
    }

    SECTION("y size mismatched with the basis leaves c = 1")
    {
        std::mt19937 rng(0);
        const Eigen::MatrixXd X = jitteredGrid(3, -1.0, 1.2, 0.04, rng);
        gpr::StableBasisND sb;
        const Eigen::MatrixXd K = directKernelFull(X);
        sb.factorizeKernel(K, /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0);
        REQUIRE(sb.rank() > 0);

        Eigen::VectorXd y_wrong_size(K.rows() - 1);
        y_wrong_size.setConstant(1.0);
        CHECK(sb.computeVarianceCalibrationFactor(y_wrong_size, 1.0e-4) == 1.0);
    }
}

TEST_CASE(
    "StableBasisND: LOO predictive score derivative matches dense inverse",
    "[hssvd][dual][loo]")
{
    std::mt19937 rng(17);
    std::normal_distribution<double> nd(0.0, 1.0);
    const Eigen::MatrixXd X = jitteredGrid(3, -0.9, 1.3, 0.03, rng);
    const int M = static_cast<int>(X.rows());
    Eigen::VectorXd f;
    Eigen::MatrixXd g;
    target(X, f, g);
    Eigen::VectorXd y(M * (1 + DIM));
    y.head(M) = f;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < DIM; ++j)
            y(M + i * DIM + j) = g(i, j);

    const Eigen::MatrixXd K = directKernelFull(X);
    Eigen::MatrixXd dK(K.rows(), K.cols());
    for (Eigen::Index i = 0; i < dK.rows(); ++i)
        for (Eigen::Index j = i; j < dK.cols(); ++j) {
            const double value =
                0.05 * std::sin(0.13 * static_cast<double>((i + 1) * (j + 2))) +
                0.01 * nd(rng);
            dK(i, j) = value;
            dK(j, i) = value;
        }

    constexpr double sigma2 = 2.0e-4;
    Eigen::MatrixXd Kreg = K;
    Kreg.diagonal().array() += sigma2;
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(Kreg);
    const Eigen::MatrixXd A =
        ldlt.solve(Eigen::MatrixXd::Identity(K.rows(), K.cols()));
    const Eigen::VectorXd alpha = A * y;
    const Eigen::VectorXd q = A.diagonal();
    const Eigen::VectorXd dense_sandwich = (A * dK * A).diagonal();
    const Eigen::VectorXd dalpha = -A * dK * alpha;
    const Eigen::VectorXd dq = -dense_sandwich;
    double derivative_ref = 0.0;
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        REQUIRE(q(i) > 0.0);
        derivative_ref +=
            0.5 * ((-1.0 / q(i) - alpha(i) * alpha(i) / (q(i) * q(i))) * dq(i) +
                   2.0 * alpha(i) * dalpha(i) / q(i));
    }

    gpr::StableBasisND sb;
    sb.factorizeKernel(K, /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0);
    const Eigen::VectorXd sandwich =
        sb.noisyInverseSandwichDiagonal(dK, sigma2);
    const double derivative =
        sb.leaveOneOutNegativeLogPredictiveDensityDirectionalDerivative(
            y, sigma2, dK);

    const double sandwich_scale =
        std::max(1.0, dense_sandwich.cwiseAbs().maxCoeff());
    INFO("rank=" << sb.rank() << " cond(Psi)=" << sb.conditionNumber()
                 << " derivative=" << derivative
                 << " reference=" << derivative_ref);
    CHECK(sb.conditionNumber() == Catch::Approx(1.0).margin(1e-10));
    CHECK((sandwich - dense_sandwich).cwiseAbs().maxCoeff() <
          1e-9 * sandwich_scale);
    CHECK(derivative == Catch::Approx(derivative_ref).epsilon(1e-9));
}

TEST_CASE("StableBasisND: dual spectrum chop keeps posterior weights accurate",
          "[hssvd][dual][chop]")
{
    constexpr Eigen::Index n = 40;
    Eigen::VectorXd s(n);
    for (Eigen::Index i = 0; i < n; ++i)
        s(i) = std::pow(0.5, static_cast<double>(i));
    Eigen::MatrixXd K = s.array().square().matrix().asDiagonal();
    Eigen::VectorXd y(n);
    for (Eigen::Index i = 0; i < n; ++i)
        y(i) = std::sin(0.17 * static_cast<double>(i + 1));

    constexpr double sigma2 = 1.0e-3;
    gpr::StableBasisND exact;
    exact.factorizeKernel(K, /*sv_rtol=*/0.0, /*sv_abs_tol=*/0.0);
    gpr::StableBasisND chopped;
    chopped.factorizeKernel(K, /*sv_rtol=*/0.0, /*sv_abs_tol=*/0.0,
                            /*sv_chop_tol=*/1.0e-6);

    const Eigen::VectorXd alpha_exact = exact.solveNoisy(y, sigma2);
    const Eigen::VectorXd alpha_chop = chopped.solveNoisy(y, sigma2);
    const double alpha_rel =
        (alpha_chop - alpha_exact).norm() / (alpha_exact.norm() + 1e-300);

    INFO("exact rank=" << exact.rank() << " chopped rank=" << chopped.rank()
                       << " alpha_rel=" << alpha_rel
                       << " cond(Psi)=" << chopped.conditionNumber());
    CHECK(chopped.rank() < exact.rank());
    CHECK(chopped.conditionNumber() == Catch::Approx(1.0).margin(1e-10));
    CHECK(alpha_rel < 1e-6);
}

TEST_CASE(
    "StableBasisND: randomized dual kernel eigenspace matches exact solve",
    "[hssvd][dual][randomized]")
{
    constexpr Eigen::Index n = 44;
    constexpr Eigen::Index r = 8;
    std::mt19937 rng(23);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd Z(n, r);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < r; ++j)
            Z(i, j) = nd(rng);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(Z);
    const Eigen::MatrixXd U =
        qr.householderQ() * Eigen::MatrixXd::Identity(n, r);
    Eigen::VectorXd s(r);
    for (Eigen::Index i = 0; i < r; ++i)
        s(i) = std::pow(0.72, static_cast<double>(i));
    const Eigen::MatrixXd K =
        U * s.array().square().matrix().asDiagonal() * U.transpose();
    Eigen::VectorXd y(n);
    for (Eigen::Index i = 0; i < n; ++i)
        y(i) = std::cos(0.13 * static_cast<double>(i + 1));

    constexpr double sigma2 = 1.0e-5;
    constexpr double sv_abs_tol = 1.0e-6;
    gpr::StableBasisND exact;
    exact.factorizeKernel(K, /*sv_rtol=*/1.0e-12, sv_abs_tol);
    gpr::StableBasisND randomized;
    randomized.factorizeKernelRandomized(K, /*sketch_size=*/12,
                                         /*n_power_iter=*/2,
                                         /*sv_rtol=*/1.0e-12, sv_abs_tol);

    const Eigen::VectorXd alpha_exact = exact.solveNoisy(y, sigma2);
    const Eigen::VectorXd alpha_randomized = randomized.solveNoisy(y, sigma2);
    const double alpha_rel =
        (alpha_randomized - alpha_exact).norm() / (alpha_exact.norm() + 1e-300);

    INFO("exact rank=" << exact.rank() << " randomized rank="
                       << randomized.rank() << " alpha_rel=" << alpha_rel
                       << " cond(Psi)=" << randomized.conditionNumber());
    CHECK(randomized.rank() == exact.rank());
    CHECK(randomized.conditionNumber() == Catch::Approx(1.0).margin(1e-10));
    CHECK(alpha_rel < 1e-8);
}

TEST_CASE(
    "StableBasisND: LAPACK RRR dual kernel eigenspace matches exact solve",
    "[hssvd][dual][lapack]")
{
    constexpr Eigen::Index n = 42;
    constexpr Eigen::Index r = 18;
    std::mt19937 rng(29);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd Z(n, r);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < r; ++j)
            Z(i, j) = nd(rng);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(Z);
    const Eigen::MatrixXd U =
        qr.householderQ() * Eigen::MatrixXd::Identity(n, r);
    Eigen::VectorXd s(r);
    for (Eigen::Index i = 0; i < r; ++i)
        s(i) = std::pow(0.78, static_cast<double>(i));
    const Eigen::MatrixXd K =
        U * s.array().square().matrix().asDiagonal() * U.transpose();
    Eigen::VectorXd y(n);
    for (Eigen::Index i = 0; i < n; ++i)
        y(i) = std::sin(0.19 * static_cast<double>(i + 1));

    constexpr double sigma2 = 1.0e-5;
    constexpr double sv_abs_tol = 1.0e-7;
    gpr::StableBasisND exact;
    exact.factorizeKernel(K, /*sv_rtol=*/1.0e-12, sv_abs_tol);
    gpr::StableBasisND rrr;
    REQUIRE(rrr.factorizeKernelLapackRrr(K, /*sv_rtol=*/1.0e-12, sv_abs_tol));

    const Eigen::VectorXd alpha_exact = exact.solveNoisy(y, sigma2);
    const Eigen::VectorXd alpha_rrr = rrr.solveNoisy(y, sigma2);
    const double alpha_rel =
        (alpha_rrr - alpha_exact).norm() / (alpha_exact.norm() + 1e-300);

    INFO("exact rank=" << exact.rank() << " rrr rank=" << rrr.rank()
                       << " alpha_rel=" << alpha_rel
                       << " cond(Psi)=" << rrr.conditionNumber());
    CHECK(rrr.rank() == exact.rank());
    CHECK(rrr.conditionNumber() == Catch::Approx(1.0).margin(1e-10));
    CHECK(alpha_rel < 1e-8);
}

TEST_CASE("StableBasisND: LAPACK RRR dual weights match exact posterior action",
          "[hssvd][dual][lapack]")
{
    constexpr Eigen::Index n = 48;
    constexpr Eigen::Index r = 24;
    std::mt19937 rng(113);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd Z(n, r);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < r; ++j)
            Z(i, j) = nd(rng);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(Z);
    const Eigen::MatrixXd U =
        qr.householderQ() * Eigen::MatrixXd::Identity(n, r);

    Eigen::VectorXd eig(r);
    for (Eigen::Index i = 0; i < r; ++i) {
        const double cluster = static_cast<double>(i / 4);
        const double offset = static_cast<double>(i % 4);
        eig(i) = std::pow(0.41, cluster) * (1.0 + 3.0e-13 * offset);
    }
    const Eigen::MatrixXd K = U * eig.asDiagonal() * U.transpose();
    Eigen::VectorXd y(n);
    for (Eigen::Index i = 0; i < n; ++i)
        y(i) = std::sin(0.23 * static_cast<double>(i + 1)) +
               0.3 * std::cos(0.17 * static_cast<double>(i + 3));

    Eigen::MatrixXd rhs(n, 5);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < rhs.cols(); ++j)
            rhs(i, j) = std::sin(0.11 * static_cast<double>((i + 1) * (j + 2)));

    constexpr double sigma2 = 2.0e-6;
    constexpr double sv_abs_tol = 0.0;
    // std::sqrt becomes constexpr only in C++26 (P1383R2); clang rejects it
    // in a constant expression before that.
    const double sv_chop_tol =
        std::sqrt(std::numeric_limits<double>::epsilon());
    gpr::StableBasisND exact;
    exact.factorizeKernel(K, /*sv_rtol=*/1.0e-13, sv_abs_tol, sv_chop_tol);
    gpr::StableBasisND rrr;
    REQUIRE(rrr.factorizeKernelLapackRrr(K, /*sv_rtol=*/1.0e-13, sv_abs_tol,
                                         sv_chop_tol));

    const gpr::StableBasisPosteriorWeights exact_weights =
        exact.noisyPosteriorWeights(y, sigma2);
    const gpr::StableBasisPosteriorWeights rrr_weights =
        rrr.noisyPosteriorWeights(y, sigma2);
    const Eigen::VectorXd exact_mu = K * exact_weights.alpha;
    const Eigen::VectorXd rrr_mu = K * rrr_weights.alpha;
    const Eigen::VectorXd exact_quad =
        exact.noisyRangeSelfQuadratic(rhs, sigma2);
    const Eigen::VectorXd rrr_quad = rrr.noisyRangeSelfQuadratic(rhs, sigma2);

    const double alpha_rel = (rrr_weights.alpha - exact_weights.alpha).norm() /
                             (exact_weights.alpha.norm() + 1e-300);
    const double mu_rel =
        (rrr_mu - exact_mu).norm() / (exact_mu.norm() + 1e-300);
    const double quad_rel =
        (rrr_quad - exact_quad).norm() / (exact_quad.norm() + 1e-300);

    INFO("exact rank=" << exact.rank() << " rrr rank=" << rrr.rank()
                       << " alpha_rel=" << alpha_rel << " mu_rel=" << mu_rel
                       << " quad_rel=" << quad_rel);
    CHECK(rrr.rank() == exact.rank());
    CHECK(rrr.conditionNumber() == Catch::Approx(1.0).margin(1e-10));
    CHECK(alpha_rel < 1e-8);
    CHECK(mu_rel < 1e-8);
    CHECK(quad_rel < 1e-8);
}

TEST_CASE("StableBasisND: LAPACK RRR factorization is repeatable bit for bit",
          "[hssvd][dual][lapack]")
{
    // Independent factorizations must preserve the retained spectrum and
    // basis exactly for a fixed kernel and LAPACK implementation.
    constexpr Eigen::Index n = 64;
    constexpr Eigen::Index r = 28;
    std::mt19937 rng(20260605);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd Z(n, r);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < r; ++j)
            Z(i, j) = nd(rng);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(Z);
    const Eigen::MatrixXd U =
        qr.householderQ() * Eigen::MatrixXd::Identity(n, r);
    Eigen::VectorXd s(r);
    for (Eigen::Index i = 0; i < r; ++i)
        s(i) = std::pow(0.83, static_cast<double>(i));
    // The noise-floor tail lies near the singular-value truncation threshold.
    Eigen::MatrixXd K =
        U * s.array().square().matrix().asDiagonal() * U.transpose();
    K.diagonal().array() += 1.0e-13;
    K = (0.5 * (K + K.transpose())).eval();

    constexpr double sv_abs_tol = 1.0e-7;
    gpr::StableBasisND first;
    gpr::StableBasisND second;
    REQUIRE(first.factorizeKernelLapackRrr(K, /*sv_rtol=*/1.0e-13, sv_abs_tol));
    REQUIRE(
        second.factorizeKernelLapackRrr(K, /*sv_rtol=*/1.0e-13, sv_abs_tol));

    REQUIRE(first.rank() == second.rank());
    REQUIRE(first.singularValues().size() == second.singularValues().size());
    REQUIRE(first.leftSingularVectors().rows() ==
            second.leftSingularVectors().rows());
    REQUIRE(first.leftSingularVectors().cols() ==
            second.leftSingularVectors().cols());
    const double sv_max_abs_diff =
        (first.singularValues() - second.singularValues())
            .cwiseAbs()
            .maxCoeff();
    const double psi_max_abs_diff =
        (first.leftSingularVectors() - second.leftSingularVectors())
            .cwiseAbs()
            .maxCoeff();
    INFO("rank=" << first.rank() << " sv_max_abs_diff=" << sv_max_abs_diff
                 << " psi_max_abs_diff=" << psi_max_abs_diff);
    CHECK(sv_max_abs_diff == 0.0);
    CHECK(psi_max_abs_diff == 0.0);
    CHECK(first.conditionNumber() == Catch::Approx(1.0).margin(1e-10));
}

TEST_CASE("StableBasisND: a bordered kernel reuses the cached spectrum",
          "[hssvd][dual][lapack]")
{
    // One new row at fixed entries of the leading block is the training
    // kernel after an appended observation. The extension must keep the
    // singular vectors a fresh DSYEVR factorization would keep.
    constexpr Eigen::Index n = 24;
    std::mt19937 rng(20261114);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd A(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            A(i, j) = nd(rng);
    Eigen::MatrixXd base = A * A.transpose();
    base.diagonal().array() += 1.0e-3;
    base = (0.5 * (base + base.transpose())).eval();

    Eigen::VectorXd border(n + 1);
    for (Eigen::Index i = 0; i < n + 1; ++i)
        border(i) = 0.1 * nd(rng);
    Eigen::MatrixXd grown(n + 1, n + 1);
    grown.setZero();
    grown.topLeftCorner(n, n) = base;
    grown.col(n) = border;
    grown.row(n) = border.transpose();
    grown(n, n) = 1.0 + std::abs(border(n));
    grown = (0.5 * (grown + grown.transpose())).eval();

    gpr::StableBasisND prefix;
    REQUIRE(prefix.factorizeKernelLapackRrr(base, /*sv_rtol=*/0.0));
    const int solves_after_prefix = prefix.lapackRrrFullSolvesForTesting();
    REQUIRE(solves_after_prefix == 1);

    REQUIRE(prefix.factorizeKernelLapackRrr(grown, /*sv_rtol=*/0.0));
    CHECK(prefix.lapackRrrExtensionsForTesting() == 1);
    CHECK(prefix.lapackRrrFullSolvesForTesting() == solves_after_prefix);

    gpr::StableBasisND fresh;
    REQUIRE(fresh.factorizeKernelLapackRrr(grown, /*sv_rtol=*/0.0));
    REQUIRE(prefix.rank() == fresh.rank());
    REQUIRE(prefix.rank() == n + 1);
    const double scale = grown.cwiseAbs().maxCoeff();
    const double tol = 1024.0 * std::sqrt(static_cast<double>(n + 1)) *
                       gpr::linalg::symmetricBackwardError(n + 1, scale);
    const double sv_diff = (prefix.singularValues() - fresh.singularValues())
                               .cwiseAbs()
                               .maxCoeff();
    const Eigen::MatrixXd prefix_proj =
        prefix.leftSingularVectors() * prefix.leftSingularVectors().transpose();
    const Eigen::MatrixXd fresh_proj =
        fresh.leftSingularVectors() * fresh.leftSingularVectors().transpose();
    const double proj_diff = (prefix_proj - fresh_proj).norm();
    INFO("sv_diff=" << sv_diff << " proj_diff=" << proj_diff << " tol=" << tol);
    CHECK(sv_diff <= tol);
    CHECK(proj_diff <= tol);
}

TEST_CASE("StableBasisND: LAPACK RRR uses value range for noise-damped tail",
          "[hssvd][dual][lapack]")
{
    Eigen::VectorXd evals(7);
    evals << 9.0, 4.0, 1.0, 1.0e-10, 1.0e-12, 1.0e-14, 1.0e-16;
    const Eigen::MatrixXd K = evals.asDiagonal();

    constexpr double sv_abs_tol = 1.0e-4;
    gpr::StableBasisND exact;
    exact.factorizeKernel(K, /*sv_rtol=*/1.0e-12, sv_abs_tol);

    gpr::StableBasisND rrr_default;
    REQUIRE(rrr_default.factorizeKernelLapackRrr(K, /*sv_rtol=*/1.0e-12,
                                                 sv_abs_tol));
    CHECK_FALSE(rrr_default.usedLapackRrrValueRangeForTesting());

    gpr::StableBasisND rrr;
    REQUIRE(rrr.factorizeKernelLapackRrr(K, /*sv_rtol=*/1.0e-12, sv_abs_tol,
                                         /*sv_chop_tol=*/0.0,
                                         /*allow_value_range=*/true));

    CHECK(rrr.usedLapackRrrValueRangeForTesting());
    CHECK(rrr.rank() == exact.rank());
    CHECK(rrr.rank() == 3);
    CHECK(rrr.conditionNumber() == Catch::Approx(1.0).margin(1e-10));
}

TEST_CASE("StableBasisND: rank-block kernel append matches full eigensolve",
          "[hssvd][dual][append]")
{
    std::mt19937 rng(17);
    std::normal_distribution<double> nd(0.0, 1.0);
    constexpr Eigen::Index n_old = 18;
    constexpr Eigen::Index n_append = 5;
    constexpr Eigen::Index n_full = n_old + n_append;
    constexpr Eigen::Index n_feat = 31;

    Eigen::MatrixXd A(n_full, n_feat);
    for (Eigen::Index i = 0; i < n_full; ++i)
        for (Eigen::Index j = 0; j < n_feat; ++j)
            A(i, j) = std::pow(0.88, static_cast<double>(j)) * nd(rng);
    const Eigen::MatrixXd K = A * A.transpose();

    gpr::StableBasisND old_basis;
    old_basis.factorizeKernel(K.topLeftCorner(n_old, n_old),
                              /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0);
    gpr::StableBasisND append_basis;
    append_basis.factorizeKernelAppend(
        old_basis, K.topRightCorner(n_old, n_append),
        K.bottomRightCorner(n_append, n_append), /*sv_rtol=*/1e-13,
        /*sv_abs_tol=*/0.0);

    gpr::StableBasisND full_basis;
    full_basis.factorizeKernel(K, /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0);

    const Eigen::MatrixXd K_append = append_basis.reconstructKernel(true);
    const Eigen::MatrixXd K_full = full_basis.reconstructKernel(true);
    const double kernel_rel =
        (K_append - K_full).norm() / (K_full.norm() + 1e-300);
    const double gram_err =
        (append_basis.leftSingularVectors().transpose() *
             append_basis.leftSingularVectors() -
         Eigen::MatrixXd::Identity(append_basis.rank(), append_basis.rank()))
            .norm();

    Eigen::VectorXd y(n_full);
    for (Eigen::Index i = 0; i < n_full; ++i)
        y(i) = std::sin(0.19 * static_cast<double>(i + 1));
    constexpr double sigma2 = 1.0e-6;
    const Eigen::VectorXd alpha_append = append_basis.solveNoisy(y, sigma2);
    const Eigen::VectorXd alpha_full = full_basis.solveNoisy(y, sigma2);
    const double alpha_rel =
        (alpha_append - alpha_full).norm() / (alpha_full.norm() + 1e-300);

    INFO("old_rank=" << old_basis.rank()
                     << " append_rank=" << append_basis.rank()
                     << " full_rank=" << full_basis.rank()
                     << " cond(Psi)=" << append_basis.conditionNumber()
                     << " kernel_rel=" << kernel_rel
                     << " alpha_rel=" << alpha_rel << " gram_err=" << gram_err);
    CHECK(append_basis.numObs() == n_full);
    CHECK(append_basis.rank() == full_basis.rank());
    CHECK(append_basis.usedFastKernelEigensolverForTesting());
    CHECK(append_basis.conditionNumber() == Catch::Approx(1.0).margin(1e-10));
    CHECK(gram_err < 1e-10);
    CHECK(kernel_rel < 1e-10);
    CHECK(alpha_rel < 1e-8);
}

TEST_CASE(
    "StableBasisND: combined noisy posterior weights reuse one projection",
    "[hssvd][dual]")
{
    std::mt19937 rng(11);
    const Eigen::MatrixXd X = jitteredGrid(3, -1.0, 1.0, 0.04, rng);
    const int M = static_cast<int>(X.rows());
    Eigen::VectorXd f;
    Eigen::MatrixXd g;
    target(X, f, g);
    Eigen::VectorXd y(M * (1 + DIM));
    y.head(M) = f;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < DIM; ++j)
            y(M + i * DIM + j) = g(i, j);

    gpr::StableBasisND sb;
    sb.factorizeKernel(directKernelFull(X), /*sv_rtol=*/1e-13,
                       /*sv_abs_tol=*/0.0);
    const double sigma2 = 1e-5;

    const gpr::StableBasisPosteriorWeights combined =
        sb.noisyPosteriorWeights(y, sigma2);
    const Eigen::VectorXd alpha = sb.solveNoisy(y, sigma2);
    const Eigen::VectorXd reduced = sb.posteriorMeanReducedCoeffs(y, sigma2);

    CHECK((combined.alpha - alpha).cwiseAbs().maxCoeff() < 1e-12);
    CHECK((combined.reduced - reduced).cwiseAbs().maxCoeff() < 1e-12);
}

// Golden values captured at commit 47c88ac7 (Psi=matrixU + gradient AXPY).
#define GOLDEN_RANK 64
#define GOLDEN_ALPHA_N 5.63379685e+02
#define GOLDEN_P_N 7.27509641e+00
#define GOLDEN_MU0 (-3.49038564e-01)
#define GOLDEN_MU1 (-8.56990861e-01)
#define GOLDEN_G00 (-3.91208562e+00)

// Golden-master regression lock for the full HS-SVD pipeline
// (factorizeGPCartesian
// -> solveNoisy -> posteriorMeanReducedCoeffs -> predictEnergy/Gradient) on a
// FIXED deterministic input. Any change to the basis, SVD path, or coeff math
// that perturbs the numeric output beyond float round-off trips this. Golden
// values captured at commit 5f4f3433 (Psi=matrixU). The GOLDEN: line prints the
// live values to ease re-baselining when an intended change shifts them.
TEST_CASE("StableBasisND: GOLDEN MASTER full pipeline (regression lock)",
          "[hssvd][golden]")
{
    const int n = 16, d = 3;
    std::mt19937 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd X(n, d);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < d; ++k)
            X(i, k) = nd(rng);
    const std::vector<Eigen::MatrixXd> jac(n, Eigen::MatrixXd::Identity(d, d));
    const Eigen::VectorXd eps = Eigen::VectorXd::Constant(d, 1.0);
    const double magn = 1.7, sigma2 = 1e-7;
    Eigen::VectorXd y(n * (1 + d));
    for (Eigen::Index i = 0; i < y.size(); ++i)
        y(i) = nd(rng);
    Eigen::MatrixXd Xq(2, d);
    Xq << 0.1, -0.2, 0.3, -0.4, 0.5, -0.6;

    gpr::StableBasisND sb;
    sb.factorizeGPCartesian(X, eps, 1.0, magn, 24, jac, true, 1e-13);
    const Eigen::VectorXd alpha = sb.solveNoisy(y, sigma2);
    const Eigen::VectorXd p = sb.posteriorMeanReducedCoeffs(y, sigma2);
    const Eigen::VectorXd mu = sb.predictEnergy(Xq, p);
    const Eigen::MatrixXd gr = sb.predictGradient(Xq, p);

    std::printf(
        "GOLDEN: rank=%d cond=%.6f alphaN=%.8e pN=%.8e mu0=%.8e "
        "mu1=%.8e g00=%.8e\n",
        sb.rank(), sb.conditionNumber(), alpha.norm(), p.norm(), mu(0), mu(1),
        gr(0, 0));

    CHECK(sb.rank() == GOLDEN_RANK);
    CHECK(sb.conditionNumber() == Catch::Approx(1.0).margin(1e-4));
    CHECK(alpha.norm() == Catch::Approx(GOLDEN_ALPHA_N).epsilon(1e-6));
    CHECK(p.norm() == Catch::Approx(GOLDEN_P_N).epsilon(1e-6));
    CHECK(mu(0) == Catch::Approx(GOLDEN_MU0).epsilon(1e-6));
    CHECK(mu(1) == Catch::Approx(GOLDEN_MU1).epsilon(1e-6));
    CHECK(gr(0, 0) == Catch::Approx(GOLDEN_G00).epsilon(1e-6));
}

TEST_CASE("StableBasisND: block-LOO directional derivative vs finite diff",
          "[blockloo]")
{
    std::mt19937 rng(7);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int n = 8;
    Eigen::MatrixXd A(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            A(i, j) = nd(rng);
    Eigen::MatrixXd K = A * A.transpose();
    K.diagonal().array() += 2.0;  // well-conditioned, full rank (no SVD chop)
    const double sigma2 = 0.1;
    Eigen::VectorXd y(n);
    for (int i = 0; i < n; ++i)
        y(i) = nd(rng);
    // two geometry blocks
    std::vector<std::vector<Eigen::Index>> groups = {{0, 1, 2, 3},
                                                     {4, 5, 6, 7}};
    Eigen::MatrixXd dKa(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            dKa(i, j) = nd(rng);
    const Eigen::MatrixXd dK = 0.5 * (dKa + dKa.transpose());

    gpr::StableBasisND sb;
    sb.factorizeKernel(K, 0.0, 0.0, 0.0);
    const double ana =
        sb.leaveOneOutNegativeLogPredictiveDensityGroupedDirectionalDerivative(
            y, sigma2, dK, groups);

    const double eps = 1e-6;
    gpr::StableBasisND sp, sm;
    sp.factorizeKernel((K + eps * dK).eval(), 0.0, 0.0, 0.0);
    sm.factorizeKernel((K - eps * dK).eval(), 0.0, 0.0, 0.0);
    const double vp =
        sp.leaveOneOutNegativeLogPredictiveDensityGrouped(y, sigma2, groups);
    const double vm =
        sm.leaveOneOutNegativeLogPredictiveDensityGrouped(y, sigma2, groups);
    const double num = (vp - vm) / (2.0 * eps);

    std::printf("[blockloo] analytic=%.8g numerical=%.8g diff=%.3g\n", ana, num,
                std::abs(ana - num));
    REQUIRE(std::abs(ana - num) < 1e-2 * (1.0 + std::abs(num)));
}

TEST_CASE(
    "StableBasisND: energy and affine posterior variance share one formula",
    "[hssvd][predict][dedup]")
{
    // Dedup invariant: both public variance entry points route through one
    // shared RKHS-range reduction (rangeVarianceFromDesign). Lock:
    //   - each entry point is bit-stable under repeated call
    //   - energy path matches the dense full-inverse stand-in in-distribution
    //     (orthogonal complement negligible on this fixture)
    //   - affine path is bit-stable and finite/non-negative; the
    //     stationary-magn full-inverse oracle mismatches range-only +
    //     non-stationary design self-norm on this path
    std::mt19937 rng(42);
    const Eigen::MatrixXd X = jitteredGrid(5, -1.5, 1.5, 0.08, rng);
    const int M = static_cast<int>(X.rows());
    Eigen::VectorXd f;
    Eigen::MatrixXd g;
    target(X, f, g);
    Eigen::VectorXd y(M * (1 + DIM));
    y.head(M) = f;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < DIM; ++j)
            y(M + i * DIM + j) = g(i, j);

    gpr::StableBasisND sb_e;
    Eigen::VectorXd eps = Eigen::VectorXd::Constant(DIM, EPS);
    sb_e.factorize(X, eps, ALPHA, /*max_degree=*/18,
                   /*gradient_enhanced=*/true);
    const Eigen::MatrixXd Xt = jitteredGrid(4, -1.2, 1.2, 0.0, rng);
    const double sigma2 = 1e-4;

    const Eigen::VectorXd var_e1 = sb_e.posteriorVarianceEnergy(Xt, sigma2);
    const Eigen::VectorXd var_e2 = sb_e.posteriorVarianceEnergy(Xt, sigma2);
    REQUIRE(var_e1.size() == Xt.rows());
    CHECK((var_e1 - var_e2).cwiseAbs().maxCoeff() == 0.0);

    const Eigen::MatrixXd K = directKernelFull(X);
    Eigen::MatrixXd Kreg = K;
    Kreg.diagonal().array() += sigma2;
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(Kreg);
    const Eigen::MatrixXd Ks = kstarEnergy(Xt, X);
    const Eigen::MatrixXd KinvKs = ldlt.solve(Ks.transpose());
    Eigen::VectorXd var_e_ref(Xt.rows());
    for (Eigen::Index i = 0; i < Xt.rows(); ++i)
        var_e_ref(i) = 1.0 - Ks.row(i).dot(KinvKs.col(i));
    CHECK((var_e1 - var_e_ref).cwiseAbs().maxCoeff() < 1e-7);

    // Affine path on a 1-D span of 4-D descriptors (same fixture shape as the
    // high-dimensional derivative kernel test).
    Eigen::VectorXd bvec(4);
    bvec << 1.0, -2.0, 0.5, 1.5;
    bvec.normalize();
    Eigen::VectorXd u(5);
    u << -1.1, -0.4, 0.2, 0.8, 1.4;
    Eigen::MatrixXd Xa(u.size(), bvec.size());
    for (Eigen::Index i = 0; i < u.size(); ++i)
        Xa.row(i) = u(i) * bvec.transpose();
    const Eigen::MatrixXd centered = Xa.rowwise() - Xa.colwise().mean();
    std::vector<Eigen::MatrixXd> jac(static_cast<std::size_t>(Xa.rows()));
    for (Eigen::Index i = 0; i < Xa.rows(); ++i) {
        Eigen::MatrixXd J(4, 2);
        J << 0.4 + 0.1 * i, -0.2, 0.3, 0.7 - 0.05 * i, -0.6 + 0.02 * i, 0.5,
            0.2, -0.4 - 0.03 * i;
        jac[static_cast<std::size_t>(i)] = J;
    }
    const Eigen::MatrixXd basis = gpr::StableBasisND::affineSpanBasis(centered);
    REQUIRE(basis.cols() == 1);
    Eigen::MatrixXd coords, residuals;
    gpr::StableBasisND::projectToAffineSpan(centered, basis, coords, residuals);
    REQUIRE(residuals.norm() < 1e-12);
    std::vector<Eigen::MatrixXd> jac_tangent(jac.size()),
        jac_normal(jac.size());
    for (std::size_t i = 0; i < jac.size(); ++i) {
        jac_tangent[i] = basis.transpose() * jac[i];
        jac_normal[i] = jac[i] - basis * jac_tangent[i];
    }
    const double magn = 1.3;
    gpr::StableBasisND sb_a;
    sb_a.factorizeGPCartesianAffine(
        coords, Eigen::VectorXd::Constant(basis.cols(), 1.0), ALPHA, magn,
        /*max_degree=*/20, jac_tangent, jac_normal, /*component_major=*/false,
        /*sv_rtol=*/1e-13, /*sketch_size=*/0, /*n_power_iter=*/2,
        /*mode_prune_rtol=*/1e-13);

    Eigen::MatrixXd Xq(3, 4);
    Xq << 0.25, -0.1, 0.35, -0.2, 1.0, -1.8, 0.9, 1.2, -0.5, 0.3, 0.1, -0.7;
    Xq = Xq.rowwise() - Xa.colwise().mean();
    Eigen::MatrixXd Uq, Rq;
    gpr::StableBasisND::projectToAffineSpan(Xq, basis, Uq, Rq);
    const double sigma2_a = 1e-6;
    const Eigen::VectorXd var_a1 =
        sb_a.posteriorVarianceEnergyAffine(Uq, Rq, sigma2_a);
    const Eigen::VectorXd var_a2 =
        sb_a.posteriorVarianceEnergyAffine(Uq, Rq, sigma2_a);
    REQUIRE(var_a1.size() == Xq.rows());
    CHECK((var_a1 - var_a2).cwiseAbs().maxCoeff() == 0.0);

    // Shared-formula co-movement: both public paths must stay finite and
    // non-negative on their fixtures (range-only never collapses extrapolation
    // to a negative clamped-to-zero spike the way the full inverse does).
    CHECK((var_e1.array().isFinite()).all());
    CHECK((var_a1.array().isFinite()).all());
    CHECK((var_e1.array() >= -1e-12).all());
    CHECK((var_a1.array() >= -1e-12).all());
}

TEST_CASE("StableBasisND: eigenTensorEpsDerivative dPhi/deps_j vs finite diff",
          "[stable_basis_nd][eps_grad]")
{
    // Tensor-dA step 2 building block: ND d Phi/d eps_j (tensor product with
    // dim j's 1D table swapped for its eps-derivative) vs central finite diff.
    const int d = 2, M = 5, maxdeg = 4, j = 0;
    Eigen::MatrixXd X(M, d);
    X << 0.10, -0.30, 0.50, 0.20, -0.40, 0.70, 0.00, -0.60, 0.25, 0.15;
    Eigen::VectorXd eps(d);
    eps << 0.6, 0.9;
    const double alpha = 1.0, scale = 1.3, h = 1e-6;
    const std::vector<Eigen::MatrixXd> jac(M, Eigen::MatrixXd::Identity(d, d));

    gpr::StableBasisND b;
    b.factorizeGPCartesian(X, eps, alpha, scale, maxdeg, jac);
    Eigen::MatrixXd Phi, dPhi;
    b.eigenTensorEpsDerivative(X, j, Phi, dPhi);

    Eigen::VectorXd epsp = eps, epsm = eps;
    epsp(j) += h;
    epsm(j) -= h;
    gpr::StableBasisND bp, bm;
    bp.factorizeGPCartesian(X, epsp, alpha, scale, maxdeg, jac);
    bm.factorizeGPCartesian(X, epsm, alpha, scale, maxdeg, jac);
    Eigen::MatrixXd Php, Phm, dtmp;
    bp.eigenTensorEpsDerivative(X, j, Php, dtmp);
    bm.eigenTensorEpsDerivative(X, j, Phm, dtmp);
    const double err = (dPhi - (Php - Phm) / (2.0 * h)).cwiseAbs().maxCoeff();
    std::printf("[nd_eps_grad] max|dPhi/deps_j - fd| = %.3e\n", err);
    REQUIRE(err < 1e-6);
}

TEST_CASE("StableBasisND: Cartesian factorization requires gradient channels",
          "[stable_basis_nd][joint_observation]")
{
    constexpr int d = 2;
    constexpr int M = 3;
    Eigen::MatrixXd X(M, d);
    X << -0.5, 0.1, 0.0, 0.2, 0.5, -0.1;
    const Eigen::VectorXd eps = Eigen::VectorXd::Ones(d);
    const std::vector<Eigen::MatrixXd> missing_gradient(M,
                                                        Eigen::MatrixXd(d, 0));

    gpr::StableBasisND basis;
    REQUIRE_THROWS_AS(
        basis.factorizeGPCartesian(X, eps, /*alpha=*/1.0, /*overall_scale=*/1.0,
                                   /*max_degree=*/3, missing_gradient),
        std::invalid_argument);
}

TEST_CASE("TwoStageEigen: reproduces the one-stage decomposition",
          "[linalg][eigen][twostage]")
{
    // Above kMinTwoStageOrder so the two-stage path actually engages, and
    // with a spectrum spanning several decades because that is the regime
    // this kernel lives in; a well-conditioned toy would not exercise the
    // reduction's accuracy at the small end.
    constexpr int n = 320;
    std::mt19937 rng(20260824);
    std::normal_distribution<double> gauss(0.0, 1.0);
    Eigen::MatrixXd q(n, n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            q(i, j) = gauss(rng);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(q);
    const Eigen::MatrixXd orth = qr.householderQ();
    Eigen::VectorXd lam(n);
    for (int i = 0; i < n; ++i)
        lam(i) = std::pow(10.0, -6.0 * static_cast<double>(i) / (n - 1));
    const Eigen::MatrixXd sym = orth * lam.asDiagonal() * orth.transpose();

    Eigen::VectorXd ev2;
    Eigen::MatrixXd evec2;
    auto& lib = gpr::linalg::TwoStageEigenLib::instance();
    if (!lib.available()) {
        WARN("LAPACK dgeqrf/dormqr/dsbevd unavailable; two-stage not tested");
        return;
    }
    REQUIRE(lib.allEigenpairs(sym, 4 * 64, ev2, evec2));
    REQUIRE(ev2.size() == n);
    REQUIRE(evec2.rows() == n);

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ref(sym);
    REQUIRE(ref.info() == Eigen::Success);

    // Eigenvalues: both ascending, compared against the spectral norm so
    // the tolerance means the same thing at both ends of six decades.
    const double scale = std::max(1.0, ref.eigenvalues().cwiseAbs().maxCoeff());
    const double eval_err =
        (ev2 - ref.eigenvalues()).cwiseAbs().maxCoeff() / scale;
    INFO("max eigenvalue error / ||A|| = " << eval_err);
    CHECK(eval_err < 1e-10);

    // Eigenvectors: signs and any degenerate subspace are arbitrary, so
    // check the property that matters instead -- that they diagonalise A
    // and are orthonormal.
    const Eigen::MatrixXd resid = sym * evec2 - evec2 * ev2.asDiagonal();
    CHECK(resid.cwiseAbs().maxCoeff() / scale < 1e-10);
    const Eigen::MatrixXd gram =
        evec2.transpose() * evec2 - Eigen::MatrixXd::Identity(n, n);
    CHECK(gram.cwiseAbs().maxCoeff() < 1e-10);
}

TEST_CASE("StableBasis cross covariance cancels an in-range query",
          "[hssvd][variance]")
{
    Eigen::MatrixXd training(16, 1);
    for (int i = 0; i < training.rows(); ++i)
        training(i, 0) = -1.5 + 0.2 * i;
    gpr::StableBasisND basis;
    basis.factorize(training, Eigen::VectorXd::Constant(1, 0.8), 1.0,
                    /*max_degree=*/2, /*gradient_enhanced=*/false);
    const Eigen::MatrixXd& psi = basis.leftSingularVectors();
    REQUIRE(psi.cols() >= 1);
    REQUIRE(psi.cols() < psi.rows());
    Eigen::MatrixXd cross = psi.col(0);
    const double sigma2 = 1e-8;
    const double noise = basis.conditionFlooredNoise(sigma2);
    const double singular = basis.singularValues()(0);
    Eigen::MatrixXd prior(1, 1);
    prior(0, 0) = 1.0 / (singular * singular + noise);
    Eigen::MatrixXd posterior;
    REQUIRE(gpr::subtractStableBasisProjectedCrossCovariance(
        basis, cross, cross, prior, sigma2, posterior));
    const double ulp =
        std::numeric_limits<double>::epsilon() * std::abs(prior(0, 0));
    // The query is a retained basis column, so the exact posterior diagonal
    // is zero. The computed one is about the prior times 1 - |psi_0|^4, and
    // the squared norm of a computed column of n entries rounds to within
    // about n eps / 2 of one, so the diagonal stays within n ulps of the
    // prior. Here the norm rounds above one: preserve the negative
    // floating-point result instead of snapping it.
    CHECK(posterior(0, 0) < 0.0);
    CHECK(posterior(0, 0) >= -static_cast<double>(psi.rows()) * ulp);
}

TEST_CASE("Bordered variance enclosure uses an extended working type",
          "[hssvd][variance][enclosure]")
{
    using gpr::extended::DoubleDouble;
    using gpr::extended::WorkingReal;
#if defined(GPR_SIMULATE_NO_EXTENDED)
    CHECK_FALSE(gpr::extended::certificationAvailable());
    CHECK(std::is_same<WorkingReal, long double>::value);
#elif defined(GPR_FORCE_DOUBLE_DOUBLE)
    CHECK(std::is_same<WorkingReal, DoubleDouble>::value);
    CHECK(gpr::extended::certificationAvailable() ==
          gpr::extended::binary64SupportsDoubleDouble());
#else
    if (gpr::extended::nativeLongDoubleIsExtended()) {
        CHECK(std::is_same<WorkingReal, long double>::value);
    } else if (gpr::extended::binary64SupportsDoubleDouble()) {
        CHECK(std::is_same<WorkingReal, DoubleDouble>::value);
    } else {
        CHECK_FALSE(gpr::extended::certificationAvailable());
    }
    CHECK(gpr::extended::certificationAvailable() ==
          (gpr::extended::nativeLongDoubleIsExtended() ||
           gpr::extended::binary64SupportsDoubleDouble()));
#endif
}

TEST_CASE(
    "Bordered variance encloses exact rational reference across kernel "
    "families",
    "[hssvd][variance][enclosure]")
{
    std::size_t fixture_index = 0;
    auto matrix_from_rows = [](const double* values, Eigen::Index rows,
                               Eigen::Index cols) {
        Eigen::MatrixXd matrix(rows, cols);
        for (Eigen::Index row = 0; row < rows; ++row)
            for (Eigen::Index col = 0; col < cols; ++col)
                matrix(row, col) = values[row * cols + col];
        return matrix;
    };
    auto cross_from_queries = [](const double* values, Eigen::Index rows,
                                 Eigen::Index queries) {
        Eigen::MatrixXd cross(rows, queries);
        for (Eigen::Index query = 0; query < queries; ++query)
            for (Eigen::Index row = 0; row < rows; ++row)
                cross(row, query) = values[query * rows + row];
        return cross;
    };
    auto check_kernel =
        [&fixture_index](const Eigen::MatrixXd& K, const Eigen::MatrixXd& Kstar,
                         const Eigen::VectorXd& prior, double sigma2) {
            gpr::StableBasisND basis;
            basis.factorizeKernel(K, /*sv_rtol=*/0.0, /*sv_abs_tol=*/0.0);
            const auto ivs = basis.noisyBorderedVarianceIntervals(
                Kstar, prior, sigma2, gpr::BorderedSchurSign::PreserveSigned);
            REQUIRE(static_cast<Eigen::Index>(ivs.size()) == Kstar.cols());
            for (Eigen::Index c = 0; c < Kstar.cols(); ++c) {
                REQUIRE(fixture_index < sizeof(kExactSchurBrackets) /
                                            sizeof(kExactSchurBrackets[0]));
                const auto& exact = kExactSchurBrackets[fixture_index++];
                const auto& iv = ivs[static_cast<std::size_t>(c)];
                CHECK(iv.upper >= iv.lower);
                CHECK(iv.lower <= exact.lower);
                CHECK(iv.upper >= exact.upper);
            }
        };

    // 1. Eigenvalue spread & near-duplicate RBF
    {
        const Eigen::Index n = 12;
        const Eigen::MatrixXd K = matrix_from_rows(kExactRbfKernel, n, n);
        const Eigen::MatrixXd Kstar = cross_from_queries(kExactRbfCross, n, 4);
        const Eigen::VectorXd prior = Eigen::VectorXd::Ones(4);
        check_kernel(K, Kstar, prior, 1e-4);
        check_kernel(K, Kstar, prior, 1e-8);
    }

    // 2. Badly scaled diagonal
    {
        const Eigen::Index n = 8;
        const Eigen::MatrixXd K = matrix_from_rows(kExactScaledKernel, n, n);
        const Eigen::MatrixXd Kstar = K.leftCols(3);
        const Eigen::VectorXd prior = K.diagonal().head(3);
        check_kernel(K, Kstar, prior, 1e-4);
    }

    // 3. Rank-deficient design-like kernel (tests k_perp complement)
    {
        const Eigen::Index n = 10;
        const Eigen::MatrixXd K = matrix_from_rows(kExactRankKernel, n, n);
        const Eigen::MatrixXd Kstar = K.leftCols(2);
        const Eigen::VectorXd prior = K.diagonal().head(2);
        check_kernel(K, Kstar, prior, 1e-4);
        check_kernel(K, Kstar, prior, 1e-8);
    }

    // A positive-definite solve matrix does not imply a positive bordered
    // Schur complement. Preserve a negative exact result without clipping.
    {
        Eigen::MatrixXd K = Eigen::MatrixXd::Ones(1, 1);
        Eigen::MatrixXd Kstar = Eigen::MatrixXd::Ones(1, 1);
        Eigen::VectorXd prior(1);
        prior(0) =
            std::nextafter(0.5, -std::numeric_limits<double>::infinity());
        check_kernel(K, Kstar, prior, 1.0);
        gpr::StableBasisND basis;
        basis.factorizeKernel(K, 0.0, 0.0);
        const auto interval =
            basis
                .noisyBorderedVarianceIntervals(
                    Kstar, prior, 1.0, gpr::BorderedSchurSign::PreserveSigned)
                .front();
        CHECK(interval.lower < 0.0);
    }
    CHECK(fixture_index ==
          sizeof(kExactSchurBrackets) / sizeof(kExactSchurBrackets[0]));
}

TEST_CASE("Bordered variance retains kernel assembly asymmetry and zero rank",
          "[hssvd][variance][enclosure]")
{
    Eigen::MatrixXd symmetric(2, 2);
    symmetric << 2.0, 0.5, 0.5, 1.0;
    Eigen::MatrixXd asymmetric = symmetric;
    asymmetric(0, 1) = 0.5001;
    asymmetric(1, 0) = 0.4999;
    const Eigen::MatrixXd cross =
        (Eigen::MatrixXd(2, 1) << 0.25, -0.125).finished();
    const Eigen::VectorXd prior = Eigen::VectorXd::Constant(1, 1.0);

    gpr::StableBasisND symmetric_basis;
    symmetric_basis.factorizeKernel(symmetric, 0.0, 0.0);
    gpr::StableBasisND asymmetric_basis;
    asymmetric_basis.factorizeKernel(asymmetric, 0.0, 0.0);
    const auto symmetric_interval =
        symmetric_basis.noisyBorderedVarianceIntervals(cross, prior, 0.1)
            .front();
    const auto asymmetric_interval =
        asymmetric_basis.noisyBorderedVarianceIntervals(cross, prior, 0.1)
            .front();
    CHECK(asymmetric_interval.upper - asymmetric_interval.lower >
          symmetric_interval.upper - symmetric_interval.lower);

    gpr::StableBasisND zero_basis;
    zero_basis.factorizeKernel(Eigen::MatrixXd::Zero(2, 2), 0.0, 0.0);
    REQUIRE(zero_basis.supportsBorderedVarianceInterval());
    const auto zero_interval = zero_basis.noisyBorderedVarianceIntervals(
        Eigen::MatrixXd::Zero(2, 1), prior, 0.1);
    REQUIRE(zero_interval.size() == 1);
    CHECK(zero_interval.front().lower <= 1.0);
    CHECK(zero_interval.front().upper >= 1.0);
}

TEST_CASE(
    "Bordered variance rejects indefinite M, floors sub-resolution noise, and "
    "caches factor builds",
    "[hssvd][variance][enclosure]")
{
    // Indefinite M must throw and cache the failure.
    Eigen::MatrixXd K_indef(3, 3);
    K_indef << 1.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 1.0;
    gpr::StableBasisND bad_basis;
    bad_basis.factorizeKernel(K_indef, 0.0, 0.0);
    Eigen::MatrixXd Kstar = Eigen::MatrixXd::Identity(3, 1);
    Eigen::VectorXd prior = Eigen::VectorXd::Ones(1);
    CHECK_THROWS_AS(bad_basis.noisyBorderedVarianceIntervals(Kstar, prior, 0.1),
                    std::runtime_error);
    const int builds_after_err = bad_basis.borderedFactorBuildsForTesting();
    CHECK_THROWS_AS(bad_basis.noisyBorderedVarianceIntervals(Kstar, prior, 0.1),
                    std::runtime_error);
    CHECK(bad_basis.borderedFactorBuildsForTesting() == builds_after_err);

    // Sub-resolution noise on a singular PSD kernel.
    Eigen::MatrixXd A_sub(4, 2);
    A_sub << 1.0, 0.2, 0.5, 1.0, -0.3, 0.7, 0.8, -0.4;
    const Eigen::MatrixXd K_sub = A_sub * A_sub.transpose();
    gpr::StableBasisND sub_basis;
    sub_basis.factorizeKernel(K_sub, 0.0, 0.0);
    // Noise below the condition floor is the floored noise every other
    // route inverts, so raw noise below it names one certified posterior.
    const auto floored_interval = sub_basis.noisyBorderedVarianceIntervals(
        K_sub.leftCols(1), K_sub.diagonal().head(1), 0.0);
    REQUIRE(floored_interval.size() == 1);
    CHECK(std::isfinite(floored_interval.front().lower));
    CHECK(floored_interval.front().upper >= floored_interval.front().lower);
    for (const double sub_floor: {1e-32, 1e-28, 1e-24}) {
        const auto same = sub_basis.noisyBorderedVarianceIntervals(
            K_sub.leftCols(1), K_sub.diagonal().head(1), sub_floor);
        REQUIRE(same.size() == 1);
        CHECK(same.front().lower == floored_interval.front().lower);
        CHECK(same.front().upper == floored_interval.front().upper);
    }
    const double floor_noise = sub_basis.conditionFlooredNoise(0.0);
    CHECK(floor_noise > 0.0);
    const auto at_floor = sub_basis.noisyBorderedVarianceIntervals(
        K_sub.leftCols(1), K_sub.diagonal().head(1), floor_noise);
    CHECK(at_floor.front().lower == floored_interval.front().lower);
    CHECK(at_floor.front().upper == floored_interval.front().upper);

    // Design-only factorizations cannot certify an exact-kernel interval.
    Eigen::MatrixXd X(10, 2);
    for (int i = 0; i < 10; ++i) {
        X(i, 0) = -1.0 + 0.22 * i;
        X(i, 1) = 0.5 * std::cos(0.4 * i);
    }
    gpr::StableBasisND cart;
    cart.factorize(X, Eigen::VectorXd::Constant(2, 0.8), 1.0, 4, false, 0.2);
    const Eigen::MatrixXd K_full = cart.reconstructKernel(false);
    CHECK_FALSE(cart.supportsBorderedVarianceInterval());
    CHECK_THROWS_AS(cart.noisyBorderedVarianceIntervals(
                        K_full.leftCols(3), K_full.diagonal().head(3), 1e-4),
                    std::runtime_error);

    // Large-n factor build caching
    const Eigen::Index n_big = 240;
    Eigen::MatrixXd K_big(n_big, n_big);
    for (Eigen::Index i = 0; i < n_big; ++i)
        for (Eigen::Index j = 0; j < n_big; ++j) {
            const double d = 0.05 * (i - j);
            K_big(i, j) = std::exp(-0.5 * d * d);
        }
    gpr::StableBasisND big_basis;
    big_basis.factorizeKernel(K_big, 0.0, 0.0);
    const auto iv1 = big_basis.noisyBorderedVarianceIntervals(
        K_big.leftCols(4), K_big.diagonal().head(4), 1e-4);
    const auto iv2 = big_basis.noisyBorderedVarianceIntervals(
        K_big.rightCols(4), K_big.diagonal().tail(4), 1e-4);
    CHECK(iv1.size() == 4);
    CHECK(iv2.size() == 4);
    CHECK(big_basis.borderedFactorBuildsForTesting() == 1);

    // Concurrent readers must reuse the single cached factor safely
    std::vector<std::vector<gpr::BorderedVarianceInterval>> thread_ivs(4);
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t]() {
            const double sig = (t % 2 == 0) ? 1e-4 : 1e-3;
            thread_ivs[static_cast<std::size_t>(t)] =
                big_basis.noisyBorderedVarianceIntervals(
                    K_big.leftCols(4), K_big.diagonal().head(4), sig);
        });
    }
    for (auto& w: workers)
        w.join();
    CHECK(big_basis.borderedFactorBuildsForTesting() == 1);
    for (int t: {0, 2}) {
        for (std::size_t c = 0; c < 4; ++c) {
            CHECK(thread_ivs[static_cast<std::size_t>(t)][c].lower ==
                  iv1[c].lower);
            CHECK(thread_ivs[static_cast<std::size_t>(t)][c].upper ==
                  iv1[c].upper);
        }
    }
}

TEST_CASE(
    "Bordered variance at zero noise encloses the mpmath Hilbert and "
    "scaled-SE schur values",
    "[hssvd][variance][enclosure][mpmath]")
{
    // Hilbert. Full rank and only moderately ill-conditioned, so the
    // condition floor leaves sigma^2 = 0 and the zero-noise factor is used.
    {
        constexpr int n = 6;
        Eigen::MatrixXd hilbert(n, n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                hilbert(i, j) = 1.0 / static_cast<double>(i + j + 1);
        Eigen::MatrixXd columns(n, 2);
        columns.col(0) = hilbert.col(0);
        for (int i = 0; i < n; ++i)
            columns(i, 1) = 1.0 / (static_cast<double>(i) + 0.5);
        Eigen::VectorXd prior(2);
        prior(0) = hilbert(0, 0);
        prior(1) = 1.0;
        gpr::StableBasisND basis;
        basis.factorizeKernel(hilbert, 0.0, 0.0);
        const auto report = basis.borderedNoiseReport(0.0);
        REQUIRE(report.floored == 0.0);
        requireEnclosesMpmath(basis, hilbert, columns, prior, 0.0);
    }

    // Diagonally scaled squared exponential. The scale makes R R^T differ
    // from R^T R, which is the zero-noise factor the enclosure must use.
    {
        constexpr int n = 6;
        const double length = 0.7;
        const double test = 0.6;
        const double test_scale = 1.5;
        const double x[n] = {0.0, 0.4, 0.9, 1.3, 1.8, 2.2};
        const double scale[n] = {1.0, 0.1, 3.0, 0.05, 2.0, 0.2};
        Eigen::MatrixXd kernel(n, n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                const double d = (x[i] - x[j]) / length;
                kernel(i, j) = scale[i] * scale[j] * std::exp(-0.5 * d * d);
            }
        }
        Eigen::MatrixXd columns(n, 2);
        columns.col(0) = kernel.col(2);
        for (int i = 0; i < n; ++i) {
            const double d = (x[i] - test) / length;
            columns(i, 1) = scale[i] * test_scale * std::exp(-0.5 * d * d);
        }
        Eigen::VectorXd prior(2);
        prior(0) = kernel(2, 2);
        prior(1) = test_scale * test_scale;
        gpr::StableBasisND basis;
        basis.factorizeKernel(kernel, 0.0, 0.0);
        const auto report = basis.borderedNoiseReport(0.0);
        REQUIRE(report.floored == 0.0);
        requireEnclosesMpmath(basis, kernel, columns, prior, 0.0);
    }
}

TEST_CASE("Bordered variance lower endpoint is valid at the requested noise",
          "[hssvd][variance][enclosure][mpmath]")
{
    // The last row is an exact null direction, so the posterior is -1/sigma2
    // there. Skew on the leading entry makes the assembly bound large enough
    // that a noise above the certificate gap and below the old raise is
    // replaced by a larger noise. -1/sigma_raised does not bound -1/sigma2.
    constexpr int n = 3;
    const double eta = 0.01;
    const double sigma2 = 0.015;
    Eigen::MatrixXd kernel = Eigen::MatrixXd::Zero(n, n);
    kernel(0, 0) = 1.0;
    kernel(1, 1) = 1.0;
    kernel(0, 1) += eta;
    kernel(1, 0) -= eta;
    const Eigen::MatrixXd symmetric = 0.5 * (kernel + kernel.transpose());
    Eigen::MatrixXd columns = Eigen::MatrixXd::Zero(n, 1);
    columns(n - 1, 0) = 1.0;
    Eigen::VectorXd prior(1);
    prior(0) = 0.0;
    gpr::StableBasisND basis;
    basis.factorizeKernel(kernel, 0.0, 0.0);
    const auto report = basis.borderedNoiseReport(sigma2);
    REQUIRE(report.certified);
    REQUIRE(report.floored == sigma2);
    // Both endpoints are proved at this noise. A larger substitute is a
    // different posterior: its lower endpoint does not bound the requested one.
    REQUIRE(report.interval == report.floored);
    requireEnclosesMpmath(basis, symmetric, columns, prior, sigma2);
}

TEST_CASE("Bordered variance clamps a negative lower endpoint by default",
          "[hssvd][variance][enclosure]")
{
    // Exact posterior variance is zero. The enclosure subtracts a positive
    // error term, so the raw lower endpoint is negative until the default
    // entry point clamps it to zero.
    Eigen::MatrixXd kernel = Eigen::MatrixXd::Ones(1, 1);
    Eigen::MatrixXd column = Eigen::MatrixXd::Ones(1, 1);
    Eigen::VectorXd prior(1);
    prior(0) = 0.5;
    gpr::StableBasisND basis;
    basis.factorizeKernel(kernel, 0.0, 0.0);
    const auto interval =
        basis.noisyBorderedVarianceIntervals(column, prior, 1.0).front();
    CHECK(interval.lower == 0.0);
    CHECK(interval.upper >= 0.0);

    // A prior one binary64 step below the quadratic form makes the upper
    // endpoint negative as well. The default entry point refuses that
    // interval instead of reporting a negative variance.
    prior(0) = std::nextafter(0.5, -std::numeric_limits<double>::infinity());
    CHECK_THROWS_AS(basis.noisyBorderedVarianceIntervals(column, prior, 1.0),
                    std::runtime_error);
}

TEST_CASE("Double-double QR reproduces its Gram factor",
          "[hssvd][variance][enclosure][extended]")
{
    using gpr::extended::DoubleDouble;
    using Matrix = Eigen::Matrix<DoubleDouble, Eigen::Dynamic, Eigen::Dynamic>;
    Matrix a(4, 3);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 3; ++j)
            a(i, j) = DoubleDouble(0.25 * (i + 1) + 0.1 * j);
    Eigen::HouseholderQR<Matrix> qr(a);
    const Matrix q = qr.householderQ() * Matrix::Identity(4, 3);
    const Matrix r =
        qr.matrixQR().topLeftCorner(3, 3).triangularView<Eigen::Upper>();
    const DoubleDouble residual = (a - q * r).norm();
    CHECK(static_cast<double>(residual) < 1e-28);

    const DoubleDouble root = gpr::extended::sqrt(DoubleDouble(2.0));
    CHECK(root.hi == std::sqrt(2.0));
    CHECK(root.lo != 0.0);
    const double reconstructed =
        static_cast<double>(root * root - DoubleDouble(2.0));
    CHECK(std::abs(reconstructed) < 1e-30);
}

TEST_CASE(
    "Bordered variance reports uncertified when extended precision is off",
    "[hssvd][variance][enclosure]")
{
    Eigen::MatrixXd kernel = Eigen::MatrixXd::Identity(2, 2);
    gpr::StableBasisND basis;
    basis.factorizeKernel(kernel, 0.0, 0.0);
    basis.assumeExtendedCertificationForTesting(false);
    const auto report = basis.borderedNoiseReport(0.1);
    CHECK_FALSE(report.certified);
    CHECK(std::isinf(report.certificate_gap));
    CHECK(report.interval == report.floored);
    CHECK_THROWS_AS(
        basis.noisyBorderedVarianceIntervals(kernel, kernel.diagonal(), 0.1),
        std::runtime_error);
    if (gpr::extended::certificationAvailable()) {
        basis.assumeExtendedCertificationForTesting(true);
        const auto restored = basis.borderedNoiseReport(0.1);
        CHECK(restored.certified);
        CHECK(restored.interval == restored.floored);
    }
}

TEST_CASE("StableBasisND: the linalg mode picks the symmetric eigensolver",
          "[hssvd][dual][lapack][determinism]")
{
    constexpr Eigen::Index n = 40;
    std::mt19937 rng(2718);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd Z(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            Z(i, j) = nd(rng);
    Eigen::VectorXd spectrum(n);
    for (Eigen::Index i = 0; i < n; ++i)
        spectrum(i) = std::pow(0.7, static_cast<double>(i));
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(Z);
    const Eigen::MatrixXd Q = qr.householderQ();
    const Eigen::MatrixXd K = Q * spectrum.asDiagonal() * Q.transpose();

    struct RestoreMode {
        gpr::linalg::DistributedFactorization mode =
            gpr::linalg::distributedFactorization();
        ~RestoreMode()
        {
            gpr::linalg::configureDistributedFactorization(mode);
        }
    } restore;
    struct Factored {
        std::string driver;
        Eigen::VectorXd singular_values;
    };
    const auto factorize = [&](gpr::linalg::DistributedFactorization mode,
                               bool value_range) {
        gpr::linalg::configureDistributedFactorization(mode);
        gpr::StableBasisND basis;
        REQUIRE(basis.factorizeKernelLapackRrr(K, /*sv_rtol=*/1.0e-13,
                                               /*sv_abs_tol=*/1.0e-10,
                                               /*sv_chop_tol=*/0.0,
                                               value_range));
        return Factored{basis.lastKernelFactorizeDriver(),
                        basis.singularValues().head(basis.rank())};
    };

    // The full spectrum comes from fastAllEigenpairs, the value range from
    // fastEigenpairsAbove. Reproducible mode has its own branch in each.
    for (const bool value_range: {false, true}) {
        CAPTURE(value_range);
        using gpr::linalg::DistributedFactorization;
        const Factored reproducible =
            factorize(DistributedFactorization::Reproducible, value_range);
        const Factored repeated =
            factorize(DistributedFactorization::Reproducible, value_range);
        const Factored library =
            factorize(DistributedFactorization::Library, value_range);

        CHECK(reproducible.driver == "eigen_qr");
        CHECK(repeated.driver == "eigen_qr");
        CHECK(library.driver == "dsyevr");
        CHECK(reproducible.singular_values == repeated.singular_values);
        REQUIRE(reproducible.singular_values.size() ==
                library.singular_values.size());
        REQUIRE(reproducible.singular_values.size() > 0);
        const double scale = reproducible.singular_values(0);
        for (Eigen::Index i = 0; i < reproducible.singular_values.size(); ++i)
            CHECK(std::abs(reproducible.singular_values(i) -
                           library.singular_values(i)) <= 1.0e-12 * scale);
    }
}

        TEST_CASE(
            "StableBasisND: default-off posteriorVarianceEnergyAffine matches "
            "develop "
            "bitwise",
            "[hssvd][affine][default-off]")
        {
            REQUIRE_FALSE(gpr::linalg::stablePosteriorVarianceEnabled());

            Eigen::VectorXd bvec(4);
            bvec << 1.0, -2.0, 0.5, 1.5;
            bvec.normalize();
            Eigen::VectorXd u(5);
            u << -1.1, -0.4, 0.2, 0.8, 1.4;
            Eigen::MatrixXd X(u.size(), bvec.size());
            for (Eigen::Index i = 0; i < u.size(); ++i)
                X.row(i) = u(i) * bvec.transpose();
            const Eigen::MatrixXd centered = X.rowwise() - X.colwise().mean();

            std::vector<Eigen::MatrixXd> jac(
                static_cast<std::size_t>(X.rows()));
            for (Eigen::Index i = 0; i < X.rows(); ++i) {
                Eigen::MatrixXd J(4, 2);
                J << 0.4 + 0.1 * i, -0.2, 0.3, 0.7 - 0.05 * i, -0.6 + 0.02 * i,
                    0.5, 0.2, -0.4 - 0.03 * i;
                jac[static_cast<std::size_t>(i)] = J;
            }

            const Eigen::MatrixXd basis =
                gpr::StableBasisND::affineSpanBasis(centered);
            REQUIRE(basis.cols() == 1);
            Eigen::MatrixXd coords;
            Eigen::MatrixXd residuals;
            gpr::StableBasisND::projectToAffineSpan(centered, basis, coords,
                                                    residuals);
            REQUIRE(residuals.norm() < 1e-12);

            std::vector<Eigen::MatrixXd> jac_tangent(jac.size()),
                jac_normal(jac.size());
            for (std::size_t i = 0; i < jac.size(); ++i) {
                jac_tangent[i] = basis.transpose() * jac[i];
                jac_normal[i] = jac[i] - basis * jac_tangent[i];
            }

            const double magn = 1.3;
            const double eps = 1.0;
            const int max_degree = 24;
            const double mode_prune_rtol = 1e-13;
            gpr::StableBasisND sb;
            sb.factorizeGPCartesianAffine(
                coords, Eigen::VectorXd::Constant(basis.cols(), eps), ALPHA,
                magn, max_degree, jac_tangent, jac_normal,
                /*component_major=*/false,
                /*sv_rtol=*/1e-13, /*sketch_size=*/0, /*n_power_iter=*/2,
                mode_prune_rtol);

            Eigen::MatrixXd Xq(2, 4);
            Xq << 0.25, -0.1, 0.35, -0.2, 1.0, -1.8, 0.9, 1.2;
            Xq = Xq.rowwise() - X.colwise().mean();
            Eigen::MatrixXd Uq, Rq;
            gpr::StableBasisND::projectToAffineSpan(Xq, basis, Uq, Rq);

            const double sigma2 = 1e-6;
            const Eigen::VectorXd actual_off =
                sb.posteriorVarianceEnergyAffine(Uq, Rq, sigma2);

            // Recompute the develop posteriorVarianceEnergyAffine formula
            // directly: designAtAffineEnergy with kself_exact(i) =
            // Phi_s.row(i).squaredNorm() fed into the long-double stacked-QR
            // rangeVarianceFromDesign path.
            const double beta =
                std::pow(1.0 + std::pow(2.0 * eps / ALPHA, 2), 0.25);
            const double delta2 = ALPHA * ALPHA / 2.0 * (beta * beta - 1.0);
            const double denom = ALPHA * ALPHA + delta2 + eps * eps;
            const double r = eps * eps / denom;
            const double lam0 = std::sqrt(ALPHA * ALPHA / denom);
            const double scl = std::sqrt(magn);

            Eigen::VectorXd lamfull(max_degree + 1);
            for (int n = 0; n <= max_degree; ++n) {
                const double s = std::sqrt(lam0) * std::pow(std::sqrt(r), n);
                lamfull(n) = scl * s;
            }
            const double thresh = mode_prune_rtol * lamfull.maxCoeff();
            std::vector<int> kept_degrees;
            for (int n = 0; n <= max_degree; ++n)
                if (lamfull(n) >= thresh) kept_degrees.push_back(n);
            const Eigen::Index N =
                static_cast<Eigen::Index>(kept_degrees.size());
            REQUIRE(N == sb.numBasis());
            Eigen::VectorXd sqrt_lam(N);
            for (Eigen::Index j = 0; j < N; ++j)
                sqrt_lam(j) =
                    lamfull(kept_degrees[static_cast<std::size_t>(j)]);

            auto eval_1d = [&](const Eigen::MatrixXd& U, Eigen::MatrixXd& Phi,
                               Eigen::MatrixXd& dPhi) {
                Phi.resize(U.rows(), N);
                dPhi.resize(U.rows(), N);
                for (Eigen::Index i = 0; i < U.rows(); ++i) {
                    const double xk = U(i, 0);
                    const double uu = ALPHA * beta * xk;
                    const double env = std::exp(-delta2 * xk * xk);
                    Eigen::VectorXd psi(max_degree + 1);
                    psi(0) = std::sqrt(beta);
                    if (max_degree >= 1)
                        psi(1) = std::sqrt(2.0) * std::sqrt(beta) * uu;
                    for (int n = 1; n < max_degree; ++n)
                        psi(n + 1) =
                            std::sqrt(2.0 / (n + 1)) * uu * psi(n) -
                            std::sqrt(static_cast<double>(n) / (n + 1)) *
                                psi(n - 1);
                    for (Eigen::Index j = 0; j < N; ++j) {
                        const int n = kept_degrees[static_cast<std::size_t>(j)];
                        Phi(i, j) = env * psi(n);
                        const double dpsi =
                            (n > 0)
                                ? ALPHA * beta * std::sqrt(2.0 * n) * psi(n - 1)
                                : 0.0;
                        dPhi(i, j) = env * (dpsi - 2.0 * delta2 * xk * psi(n));
                    }
                }
            };

            const Eigen::Index affine_full_dim = jac_normal[0].rows();
            const Eigen::Index ncols = N * (1 + affine_full_dim);
            Eigen::MatrixXd Phi_train, dPhi_train;
            eval_1d(coords, Phi_train, dPhi_train);
            const Eigen::MatrixXd Phi_s_train =
                Phi_train.array().rowwise() * sqrt_lam.transpose().array();
            const Eigen::MatrixXd dPhi_s_train =
                dPhi_train.array().rowwise() * sqrt_lam.transpose().array();

            const Eigen::Index M = coords.rows();
            Eigen::Index ngrad = 0;
            for (const auto& J: jac_tangent)
                ngrad += J.cols();
            const Eigen::Index nobs = M + ngrad;
            Eigen::MatrixXd A_train = Eigen::MatrixXd::Zero(nobs, ncols);
            A_train.block(0, 0, M, N) = Phi_s_train;
            const double sqrt2 = std::sqrt(2.0);
            Eigen::Index row = M;
            for (Eigen::Index i = 0; i < M; ++i) {
                const auto ui = static_cast<std::size_t>(i);
                for (Eigen::Index comp = 0; comp < jac_tangent[ui].cols();
                     ++comp) {
                    A_train.block(row, 0, 1, N) =
                        jac_tangent[ui](0, comp) * dPhi_s_train.row(i);
                    for (Eigen::Index p = 0; p < affine_full_dim; ++p) {
                        A_train.block(row, (p + 1) * N, 1, N) =
                            sqrt2 * jac_normal[ui](p, comp) *
                            Phi_s_train.row(i);
                    }
                    ++row;
                }
            }

            Eigen::MatrixXd Phi_q, dPhi_q;
            eval_1d(Uq, Phi_q, dPhi_q);
            const Eigen::MatrixXd Phi_s_q =
                Phi_q.array().rowwise() * sqrt_lam.transpose().array();
            Eigen::VectorXd kself_develop(Uq.rows());
            for (Eigen::Index i = 0; i < Uq.rows(); ++i)
                kself_develop(i) = Phi_s_q.row(i).squaredNorm();
            Eigen::MatrixXd A_E = Eigen::MatrixXd::Zero(Uq.rows(), ncols);
            for (Eigen::Index i = 0; i < Uq.rows(); ++i) {
                const double scale = std::exp(-Rq.row(i).squaredNorm());
                A_E.block(i, 0, 1, N) = scale * Phi_s_q.row(i);
                for (Eigen::Index p = 0; p < affine_full_dim; ++p)
                    A_E.block(i, (p + 1) * N, 1, N) =
                        scale * sqrt2 * Rq(i, p) * Phi_s_q.row(i);
            }

            using Extended = long double;
            using ExtendedMatrix =
                Eigen::Matrix<Extended, Eigen::Dynamic, Eigen::Dynamic>;
            using ExtendedVector = Eigen::Matrix<Extended, Eigen::Dynamic, 1>;
            const double sigma2_eff = sb.conditionFlooredNoise(sigma2);
            const Extended sigma2_ext = static_cast<Extended>(sigma2_eff);
            const Extended s_sig = std::sqrt(sigma2_ext);
            const ExtendedMatrix A_train_ext = A_train.cast<Extended>();
            ExtendedMatrix stacked(ncols + nobs, nobs);
            stacked.topRows(ncols) = A_train_ext.transpose();
            stacked.bottomRows(nobs) =
                s_sig * ExtendedMatrix::Identity(nobs, nobs);
            Eigen::HouseholderQR<ExtendedMatrix> qr(stacked);
            const ExtendedMatrix R_m =
                qr.matrixQR()
                    .topLeftCorner(nobs, nobs)
                    .template triangularView<Eigen::Upper>();
            const Eigen::MatrixXd Kstar = A_E * A_train.transpose();
            Eigen::VectorXd expected_develop(Uq.rows());
            for (Eigen::Index i = 0; i < Uq.rows(); ++i) {
                const ExtendedVector a_star =
                    A_E.row(i).transpose().cast<Extended>();
                const Extended a_norm2 = a_star.squaredNorm();
                const ExtendedVector ks =
                    Kstar.row(i).transpose().cast<Extended>();
                ExtendedVector w = ks;
                R_m.transpose()
                    .template triangularView<Eigen::Lower>()
                    .solveInPlace(w);
                ExtendedVector u_vec = w;
                R_m.template triangularView<Eigen::Upper>().solveInPlace(u_vec);
                const ExtendedVector res =
                    a_star - A_train_ext.transpose() * u_vec;
                Extended value =
                    res.squaredNorm() + sigma2_ext * u_vec.squaredNorm();
                const Extended kself = static_cast<Extended>(kself_develop(i));
                value += kself - a_norm2;
                double hi = static_cast<double>(value);
                if (static_cast<Extended>(hi) < value)
                    hi = std::nextafter(
                        hi, std::numeric_limits<double>::infinity());
                expected_develop(i) = hi;
            }

            REQUIRE(actual_off.size() == expected_develop.size());
            for (Eigen::Index i = 0; i < actual_off.size(); ++i) {
                char msg[160];
                std::snprintf(msg, sizeof(msg),
                              "i=%lld expected_develop=%a actual_off=%a",
                              static_cast<long long>(i), expected_develop(i),
                              actual_off(i));
                INFO(msg);
                CHECK(std::memcmp(&actual_off(i), &expected_develop(i),
                                  sizeof(double)) == 0);
            }

            gpr::linalg::configureStablePosteriorVariance(true);
            const Eigen::VectorXd actual_on =
                sb.posteriorVarianceEnergyAffine(Uq, Rq, sigma2);
            gpr::linalg::configureStablePosteriorVariance(false);
            CHECK(std::memcmp(actual_off.data(), actual_on.data(),
                              static_cast<std::size_t>(actual_off.size()) *
                                  sizeof(double)) != 0);
        }

        TEST_CASE(
            "Bordered Cholesky variance has local rather than N-scaled error",
            "[variance][cholesky][accuracy]")
        {
            const StablePosteriorVarianceScope stable_variance;
            constexpr long double target_variance = 0.01L;
            constexpr std::array<Eigen::Index, 5> orders = {8, 32, 128, 512,
                                                            8192};
            std::array<long double, orders.size()> old_errors{};

            for (std::size_t sample = 0; sample < orders.size(); ++sample) {
                const Eigen::Index order = orders[sample];
                const double entry = std::sqrt(
                    static_cast<double>((1.0L - target_variance) /
                                        static_cast<long double>(order)));
                Eigen::MatrixXd whitened(order, 1);
                // Synthetic diagonal Cholesky fit with cond(K) near 1/eps.
                // Powers of two make k_i/L_ii exact, so the ill-conditioned
                // triangular solve isolates the rounding error of the
                // bordered-pivot update.
                constexpr int factor_exponent =
                    std::numeric_limits<double>::digits / 2;
                for (Eigen::Index row = 0; row < order; ++row) {
                    const int exponent =
                        static_cast<int>(factor_exponent * row /
                                         std::max<Eigen::Index>(1, order - 1));
                    const double factor_diagonal = std::ldexp(1.0, -exponent);
                    const double cross = std::ldexp(entry, -exponent);
                    whitened(row, 0) = cross / factor_diagonal;
                }
                const Eigen::VectorXd prior = Eigen::VectorXd::Ones(1);

                double old_projection = 0.0;
                for (Eigen::Index row = 0; row < order; ++row)
                    old_projection += whitened(row, 0) * whitened(row, 0);
                const double old_variance = prior(0) - old_projection;
                const double new_variance =
                    gpr::linalg::borderedCholeskyDiagonal(prior, whitened)(0);

                // Every entry is identical, so this closed long-double
                // expression is the high-precision value for the binary64
                // inputs without an order-length accumulation.
                const long double entry_wide = static_cast<long double>(entry);
                const long double reference =
                    1.0L -
                    static_cast<long double>(order) * entry_wide * entry_wide;
                const long double old_error = std::abs(
                    static_cast<long double>(old_variance) - reference);
                const long double new_error = std::abs(
                    static_cast<long double>(new_variance) - reference);
                old_errors[sample] = old_error;

                const long double binary64_roundoff =
                    static_cast<long double>(
                        std::numeric_limits<double>::epsilon()) *
                    std::abs(reference);
                // The reference uses one square, one integer product, and one
                // subtraction in extended precision.
                constexpr int reference_operations = 3;
                const long double reference_roundoff =
                    reference_operations *
                    std::numeric_limits<long double>::epsilon();
                CHECK(new_error <= binary64_roundoff + reference_roundoff);
                std::printf(
                    "[variance-error] N=%lld old=%.3Le new=%.3Le "
                    "old/(eps*variance)=%.3Le\n",
                    static_cast<long long>(order), old_error, new_error,
                    old_error / binary64_roundoff);
            }

            const long double order_ratio =
                static_cast<long double>(orders.back()) / orders.front();
            CHECK(old_errors.back() >
                  std::sqrt(order_ratio) * old_errors.front());
        }

        TEST_CASE(
            "StableBasis variance floor and error do not grow with "
            "observations",
            "[hssvd][variance][floor][accuracy]")
        {
            const StablePosteriorVarianceScope stable_variance;
            constexpr std::array<Eigen::Index, 2> orders = {16, 256};
            std::array<double, orders.size()> floors{};
            constexpr double requested_noise = 0.0;

            for (std::size_t sample = 0; sample < orders.size(); ++sample) {
                const Eigen::Index order = orders[sample];
                Eigen::MatrixXd kernel = Eigen::MatrixXd::Zero(order, order);
                kernel(0, 0) = 1.0;
                gpr::StableBasisND basis;
                basis.factorizeKernel(kernel, /*sv_rtol=*/0.0,
                                      /*sv_abs_tol=*/0.0,
                                      /*sv_chop_tol=*/0.0);
                floors[sample] = basis.varianceFlooredNoise(requested_noise);

                const double eps = std::numeric_limits<double>::epsilon();
                const double expected = eps / (1.0 - eps);
                CHECK(floors[sample] == Catch::Approx(expected));
                const double old_floor =
                    static_cast<double>(order) * eps /
                    (1.0 - static_cast<double>(order) * eps);
                std::printf("[variance-floor] N=%lld old=%.17g new=%.17g\n",
                            static_cast<long long>(order), old_floor,
                            floors[sample]);
            }
            CHECK(floors.front() == floors.back());

            // The variance floor is local, but inverse/mean/objective paths
            // still apply the n*eps eigenspace-projector bound. In a rank-one
            // fit, a target in the exact complement exposes that conditioning
            // floor directly.
            constexpr Eigen::Index conditioning_order = 256;
            Eigen::MatrixXd rank_one =
                Eigen::MatrixXd::Zero(conditioning_order, conditioning_order);
            rank_one(0, 0) = 1.0;
            gpr::StableBasisND conditioned;
            conditioned.factorizeKernel(rank_one, /*sv_rtol=*/0.0,
                                        /*sv_abs_tol=*/0.0,
                                        /*sv_chop_tol=*/0.0);
            Eigen::VectorXd complement =
                Eigen::VectorXd::Zero(conditioning_order);
            complement(1) = 1.0;
            const double eps = std::numeric_limits<double>::epsilon();
            const double conditioning_floor =
                static_cast<double>(conditioning_order) * eps /
                (1.0 - static_cast<double>(conditioning_order) * eps);
            const Eigen::VectorXd solved =
                conditioned.solveNoisy(complement, 0.0);
            REQUIRE(solved.size() == conditioning_order);
            CHECK(solved(1) == Catch::Approx(1.0 / conditioning_floor));

            // A well-conditioned full-rank spectrum needs no artificial floor,
            // so a zero-noise request has no positive noise to invert and is an
            // error.
            gpr::StableBasisND full_rank;
            full_rank.factorizeKernel(Eigen::MatrixXd::Identity(4, 4),
                                      /*sv_rtol=*/0.0, /*sv_abs_tol=*/0.0,
                                      /*sv_chop_tol=*/0.0);
            CHECK_THROWS_AS(full_rank.posteriorVarianceDiagonal(
                                Eigen::MatrixXd::Identity(4, 4),
                                Eigen::VectorXd::Ones(4), 0.0),
                            gpr::linalg::StableVarianceError);

            // A full-rank diagonal fit gives a closed high-precision eigenbasis
            // reference. Two columns exercise energy/derivative marginals;
            // their linear combination exercises the directional-action path.
            constexpr Eigen::Index order = 128;
            constexpr long double requested = 0.01L;
            Eigen::MatrixXd kernel = Eigen::MatrixXd::Identity(order, order);
            gpr::StableBasisND basis;
            basis.factorizeKernel(kernel, /*sv_rtol=*/0.0, /*sv_abs_tol=*/0.0,
                                  /*sv_chop_tol=*/0.0);
            const double sigma2 =
                basis.varianceFlooredNoise(static_cast<double>(requested));
            Eigen::MatrixXd cross(order, 2);
            const double first = std::sqrt(0.99 / static_cast<double>(order));
            const double second = std::sqrt(0.79 / static_cast<double>(order));
            cross.col(0).setConstant(first);
            cross.col(1).setConstant(second);
            Eigen::VectorXd prior(2);
            prior << 1.0, 0.8;

            const Eigen::VectorXd variance =
                basis.posteriorVarianceDiagonal(cross, prior, sigma2);
            REQUIRE(variance.size() == 2);
            for (Eigen::Index column = 0; column < cross.cols(); ++column) {
                const long double coordinate =
                    static_cast<long double>(cross(0, column));
                const long double represented =
                    static_cast<long double>(order) * coordinate * coordinate;
                const long double reference =
                    static_cast<long double>(prior(column)) - represented +
                    static_cast<long double>(sigma2) /
                        (1.0L + static_cast<long double>(sigma2)) * represented;
                const long double error = std::abs(
                    static_cast<long double>(variance(column)) - reference);
                const long double bound =
                    std::numeric_limits<double>::epsilon() *
                        std::abs(reference) +
                    3 * std::numeric_limits<long double>::epsilon();
                CHECK(error <= bound);
            }

            const Eigen::VectorXd weights =
                (Eigen::VectorXd(2) << 0.5, -0.25).finished();
            const Eigen::MatrixXd prior_matrix = prior.asDiagonal();
            const double action = basis.posteriorVarianceAction(
                cross, prior_matrix, weights, sigma2);
            const Eigen::VectorXd cross_action = cross * weights;
            const double prior_action = weights.dot(prior_matrix * weights);
            const double action_reference = basis.posteriorVarianceDiagonal(
                cross_action, Eigen::VectorXd::Constant(1, prior_action),
                sigma2)(0);
            const double action_eps = static_cast<double>(weights.size()) *
                                      std::numeric_limits<double>::epsilon();
            const double action_roundoff =
                action_eps / (1.0 - action_eps) * std::abs(action_reference);
            CHECK(std::abs(action - action_reference) <= action_roundoff);
        }

        namespace {

        using LongMatrix =
            Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
        using LongVector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;

        // Posterior of the finite feature model f = A w, w ~ N(0, I), observed
        // as y = A_train w + noise, evaluated in extended precision from the
        // design matrices of the basis under test.
        struct ReferencePosterior {
            LongVector mean;
            LongVector variance;
            LongVector prior;
        };

        ReferencePosterior referencePosterior(
            const Eigen::MatrixXd& training_design,
            const Eigen::MatrixXd& query_design,
            const Eigen::VectorXd& prior_diagonal, const Eigen::VectorXd& y,
            double sigma2)
        {
            const LongMatrix train = training_design.cast<long double>();
            const LongMatrix query = query_design.cast<long double>();
            LongMatrix noisy = train * train.transpose();
            noisy.diagonal().array() += static_cast<long double>(sigma2);
            const Eigen::LDLT<LongMatrix> factor(noisy);
            const LongMatrix cross = query * train.transpose();
            const LongVector alpha = factor.solve(y.cast<long double>());
            const LongMatrix solved = factor.solve(cross.transpose());
            ReferencePosterior reference;
            reference.mean = cross * alpha;
            reference.prior = prior_diagonal.cast<long double>();
            reference.variance.resize(cross.rows());
            for (Eigen::Index row = 0; row < cross.rows(); ++row)
                reference.variance(row) =
                    reference.prior(row) - cross.row(row).dot(solved.col(row));
            return reference;
        }

        Eigen::MatrixXd jitteredCube(int side, int dim, double lo, double hi,
                                     double jitter, std::mt19937& rng)
        {
            std::uniform_real_distribution<double> jd(-jitter, jitter);
            Eigen::Index count = 1;
            for (int axis = 0; axis < dim; ++axis)
                count *= side;
            Eigen::MatrixXd X(count, dim);
            for (Eigen::Index row = 0; row < count; ++row) {
                Eigen::Index rest = row;
                for (int axis = 0; axis < dim; ++axis) {
                    const int cell = static_cast<int>(rest % side);
                    rest /= side;
                    X(row, axis) = lo + (hi - lo) * cell / (side - 1) + jd(rng);
                }
            }
            return X;
        }

        Eigen::VectorXd smoothObservations(Eigen::Index count)
        {
            Eigen::VectorXd y(count);
            for (Eigen::Index i = 0; i < count; ++i)
                y(i) = std::sin(0.37 * static_cast<double>(i + 1)) +
                       0.25 * std::cos(1.3 * static_cast<double>(i));
            return y;
        }

        // Unit roundoff times the accumulation length of the rounded design
        // entries: each entry is a product of dim Hermite factors, a Gaussian
        // weight and the square root of an eigenvalue, so its relative error is
        // a small multiple of dim + degree roundings, and ExactSum adds no
        // error of its own.
        double designEntryRoundoff(int dim, int degree)
        {
            return static_cast<double>(dim + degree + 2) *
                   std::numeric_limits<double>::epsilon();
        }

        }  // namespace

        namespace {

        template <typename Work>
        void checkVarianceScaleRoundsOutward()
        {
            using namespace gpr::extended;
            const double eps = std::ldexp(1.0, -52);

            // scale = 1 - 2^-52. The exact product (1 + 2^-52)(1 - 2^-52) is
            // 1 - 2^-104, below 1 by less than any rounding to nearest sees.
            // The endpoints take one working step outward on the scale and one
            // on the product, so the upper endpoint is the binary64 above 1, 1
            // + 2^-52, and the lower the binary64 below 1.
            const auto below = varianceScaleEnclosure<Work>(1.0, 1.0 - eps);
            REQUIRE(below.valid);
            CHECK(scaledLowerBound<Work>(1.0 + eps, below) == 1.0 - 0.5 * eps);
            CHECK(scaledUpperBound<Work>(1.0 + eps, below) == 1.0 + eps);

            // scale = 1 + 2^-52. The exact product is 1 + 2 eps + 2^-104, above
            // the binary64 number 1 + 2 eps by less than a rounding to nearest
            // keeps. The outward steps give the exact interval [1 + eps, 1 + 3
            // eps].
            const auto above = varianceScaleEnclosure<Work>(1.0, 1.0 + eps);
            REQUIRE(above.valid);
            CHECK(scaledUpperBound<Work>(1.0 + eps, above) == 1.0 + 3.0 * eps);
            CHECK(scaledLowerBound<Work>(1.0 + eps, above) == 1.0 + eps);

            CHECK(scaledLowerBound<Work>(0.0, above) == 0.0);
            CHECK(scaledUpperBound<Work>(0.0, above) == 0.0);
            // A negative endpoint is bounded with the opposite end of the
            // scale.
            CHECK(scaledLowerBound<Work>(-(1.0 + eps), above) ==
                  -(1.0 + 3.0 * eps));
            CHECK(scaledUpperBound<Work>(-(1.0 + eps), above) == -(1.0 + eps));

            if constexpr (std::is_same_v<Work, long double>) {
#if defined(__SIZEOF_FLOAT128__)
                using ExactScaleReal = __float128;
#else
                using ExactScaleReal = long double;
#endif
                const double y = 0x1.829dfa44f58cap+0;
                const double value = 0x1.b66efafe9d71cp+0;
                const auto scale = varianceScaleEnclosure<Work>(y, 1.0);
                REQUIRE(scale.valid);
                const ExactScaleReal exact = static_cast<ExactScaleReal>(y) *
                                             static_cast<ExactScaleReal>(y) *
                                             static_cast<ExactScaleReal>(value);
                CHECK(gpr_test::exactLessEqual(
                    static_cast<ExactScaleReal>(
                        scaledLowerBound<Work>(value, scale)),
                    exact));
                CHECK(gpr_test::exactLessEqual(
                    exact, static_cast<ExactScaleReal>(
                               scaledUpperBound<Work>(value, scale))));
            }

            CHECK_FALSE(varianceScaleEnclosure<Work>(1.0, 0.0).valid);
            CHECK_FALSE(varianceScaleEnclosure<Work>(
                            1.0, std::numeric_limits<double>::infinity())
                            .valid);
            CHECK_FALSE(varianceScaleEnclosure<Work>(
                            std::numeric_limits<double>::quiet_NaN(), 1.0)
                            .valid);
        }

        }  // namespace

        TEST_CASE(
            "Variance scale enclosure rounds outward in every working type",
            "[hssvd][variance][enclosure][extended]")
        {
            using gpr::extended::DoubleDouble;
            // The double-double instance is the path a platform whose long
            // double is binary64 takes. The product it forms is exact, so the
            // endpoint depends only on the outward step and not on a native
            // extended type. The long double instance needs the extra
            // significand bits: where long double is binary64 it is not a
            // working type and the pins below 2^-52 do not hold.
            checkVarianceScaleRoundsOutward<DoubleDouble>();
            if constexpr (gpr::extended::nativeLongDoubleIsExtended())
                checkVarianceScaleRoundsOutward<long double>();
            checkVarianceScaleRoundsOutward<gpr::extended::WorkingReal>();
        }

        TEST_CASE(
            "Double-double variance scale retains a normal minimum square",
            "[hssvd][variance][enclosure][extended]")
        {
            using gpr::extended::DoubleDouble;
            using gpr::extended::varianceScaleEnclosure;
            const double minimum = std::numeric_limits<double>::min();
            for (const double y_scale:
                 {std::sqrt(minimum), std::sqrt(1.5 * minimum),
                  std::sqrt(2.0 * minimum)}) {
                INFO(std::hexfloat << "y_scale = " << y_scale);
                const DoubleDouble exact_square =
                    DoubleDouble(y_scale) * DoubleDouble(y_scale);
                const auto scale =
                    varianceScaleEnclosure<DoubleDouble>(y_scale, 1.0);
                REQUIRE(scale.valid);
                CHECK(scale.lower > DoubleDouble(0.0));
                CHECK(scale.lower <= exact_square);
                CHECK(exact_square <= scale.upper);
            }
        }

        TEST_CASE("Outward product brackets a binary64 product exactly",
                  "[hssvd][variance][enclosure]")
        {
            const double eps = std::ldexp(1.0, -52);
            double down = 0.0, up = 0.0;
            gpr::extended::outwardProduct(1.0 + eps, 1.0 - eps, down, up);
            CHECK(down == 1.0 - 0.5 * eps);
            CHECK(up == 1.0);
            gpr::extended::outwardProduct(1.0 + eps, 1.0 + eps, down, up);
            CHECK(down == 1.0 + 2.0 * eps);
            CHECK(up == 1.0 + 3.0 * eps);
            // Representable products are exact in both bounds.
            gpr::extended::outwardProduct(0.75, 4.0, down, up);
            CHECK(down == 3.0);
            CHECK(up == 3.0);
            gpr::extended::outwardProduct(0.0, 5.0, down, up);
            CHECK(down == 0.0);
            CHECK(up == 0.0);
            const double huge = std::numeric_limits<double>::max();
            gpr::extended::outwardProduct(huge, 2.0, down, up);
            CHECK(down == huge);
            CHECK(std::isinf(up));
        }

        namespace {

        // A rank-one kernel whose symmetric part is diag(4, 0, 0, 0) and whose
        // assembly asymmetry is an exact antisymmetric block. Every residual of
        // the bordered factor other than the assembly bound is exactly zero, so
        // eps_K is known in closed form.
        Eigen::MatrixXd rankOneAsymmetricKernel(double eta)
        {
            Eigen::MatrixXd kernel = Eigen::MatrixXd::Zero(4, 4);
            kernel(0, 0) = 4.0;
            kernel(1, 2) = eta;
            kernel(1, 3) = eta;
            kernel(2, 1) = -eta;
            kernel(3, 1) = -eta;
            return kernel;
        }

        }  // namespace

        TEST_CASE("Bordered noise report decides certification after scaling",
                  "[hssvd][variance][enclosure]")
        {
            const double eta = std::ldexp(1.0, -20);
            gpr::StableBasisND basis;
            basis.factorizeKernel(rankOneAsymmetricKernel(eta), 0.0, 0.0);
            REQUIRE(gpr::extended::certificationAvailable());

            const auto zero = basis.borderedNoiseReport(0.0);
            const double gap = zero.certificate_gap;
            REQUIRE(gap > 0.0);
            // The gap is eps_K rounded outward. eps_K is the assembly bound 2
            // eta plus the residual bounds, each positive. With the x87 long
            // double the residual bounds (about 1e-19 relative) put the gap
            // above the two steps over 2 eta that the exact-zero residuals
            // gave; with double-double they are about 1e-32, below binary64,
            // and the gap is those two steps exactly. The pin follows the
            // working type the build selected, which is double-double wherever
            // long double is binary64, not only under GPR_FORCE_DOUBLE_DOUBLE.
            // No pin is derived for a binary128 long double; its residual
            // bounds are below the x87 ones, so the gap lies between the two
            // steps and the x87 value.
            using Work = gpr::extended::WorkingReal;
            const double two_steps =
                std::nextafter(std::nextafter(2.0 * eta, 1.0), 1.0);
            constexpr double kX87Gap = 0x1.0000000005c02p-19;
            if constexpr (std::is_same_v<Work, gpr::extended::DoubleDouble>) {
                REQUIRE(gap == 0x1.0000000000002p-19);
                REQUIRE(gap == two_steps);
            } else if constexpr (std::numeric_limits<Work>::digits == 64) {
                REQUIRE(gap == kX87Gap);
                REQUIRE(gap > two_steps);
            } else {
                REQUIRE(gap >= two_steps);
                REQUIRE(gap <= kX87Gap);
            }
            const double floored = std::nextafter(gap, 2.0 * gap);
            const auto trained = basis.borderedNoiseReport(floored);
            REQUIRE(trained.floored == floored);
            REQUIRE(trained.certificate_gap == gap);
            // One binary64 step above the gap certifies in training units.
            CHECK(trained.certified);

            const auto unit = basis.borderedNoiseReport(floored, 1.0);
            CHECK(unit.floored == floored);
            CHECK(unit.certificate_gap == gap);
            CHECK(unit.requested == floored);
            CHECK(unit.interval == unit.floored);
            CHECK(unit.certified);

            const auto doubled = basis.borderedNoiseReport(floored, 2.0);
            CHECK(doubled.floored == 2.0 * floored);
            CHECK(doubled.certificate_gap == 2.0 * gap);
            CHECK(doubled.certified);

            // Under 1 + 2^-52 the exact scaled floored is f + r ulp(f) and the
            // exact scaled gap is g + r' ulp(g), with r, r' in (1, 2). Rounded
            // outward the floored is f + ulp and the gap g + 2 ulp. f = g +
            // ulp(g), so the two meet and the unit gap is gone.
            const double eps = std::ldexp(1.0, -52);
            const double after_ulp = std::nextafter(floored, 2.0 * floored);
            const double gap_ulp = std::nextafter(gap, 2.0 * gap);
            REQUIRE(gap_ulp == floored);
            REQUIRE(std::ilogb(after_ulp) == std::ilogb(gap));
            const double collapse_scale = 1.0 + eps;
            const auto collapsed =
                basis.borderedNoiseReport(floored, collapse_scale);
            CHECK(collapsed.floored == after_ulp);
            CHECK(collapsed.certificate_gap ==
                  std::nextafter(gap_ulp, 2.0 * gap));
            CHECK(collapsed.floored == collapsed.certificate_gap);
            CHECK(collapsed.interval == collapsed.floored);
            CHECK_FALSE(collapsed.certified);
            // The decision is exactly floored > gap on the reported endpoints.
            for (const double scale: {1.0, 0.5, 1.0 + eps, 1.0 + 2.0 * eps, 3.0,
                                      1.0 - 0.5 * eps, 1.0e-3, 7.0e5}) {
                const auto report = basis.borderedNoiseReport(floored, scale);
                INFO("scale = " << scale);
                CHECK(report.certified ==
                      (report.floored > report.certificate_gap));
                CHECK(report.floored >= report.requested);
            }
            // The floor never lowers the reported noise: requested and floored
            // round the same way, whatever the scale.
            double scale = 0.37;
            for (int step = 0; step < 64; ++step) {
                scale = std::fmod(scale * 7.3 + 0.11, 9.9) + 0.1;
                const auto report = basis.borderedNoiseReport(floored, scale);
                INFO("scale = " << std::setprecision(17) << scale);
                CHECK(report.floored >= report.requested);
                CHECK(report.requested > 0.0);
            }
            CHECK_THROWS_AS(basis.borderedNoiseReport(floored, 0.0),
                            std::runtime_error);
            CHECK_THROWS_AS(
                basis.borderedNoiseReport(
                    floored, std::numeric_limits<double>::infinity()),
                std::runtime_error);
        }

        TEST_CASE("Bordered eps_K counts the operations inside its sum",
                  "[hssvd][variance][enclosure]")
        {
            using Work = gpr::extended::WorkingReal;
            const double eta = std::ldexp(1.0, -20);
            gpr::StableBasisND basis;
            basis.factorizeKernel(rankOneAsymmetricKernel(eta), 0.0, 0.0);

            double hi = 0.0, lo = 0.0;
            int operations = 0;
            basis.borderedEpsKForTesting(hi, lo, operations);
            INFO(std::setprecision(17)
                 << "eps_K hi " << hi << " lo " << lo << " eta " << eta);
            const Work eps_k = Work(hi) + Work(lo);
            // Hand count for this kernel, whose factor B is 4 by 1 (its
            // symmetric part is diag(4, 0, 0, 0)): five additions combine the
            // six contributions, and the norm of B alone is 4 squares, 3 sums
            // and a root (5 operations), 7 with the sum and product around it.
            // That is deeper than eps_pos (5) and eps_bb (5), so it sets the
            // depth: 5 + 7 = 12. The old constant 4 + 5 + 2 = 11 left out the
            // norm.
            CHECK(operations == 5 + (4 * 1 + 3));
            CHECK(operations == 12);

            // eps_K against bounds from the stored kernel alone: at least the
            // assembly error less lambda_min of the exact symmetric part, and
            // within the resolution of the binary64 eigenpairs above it.
            const gpr_test::KernelSpectrum spectrum =
                gpr_test::mpmathKernelSpectrum(
                    basis.borderedKernelForTesting());
            REQUIRE(spectrum.n == 4);
            CHECK(spectrum.lambda_min_lower <= 0.0);
            CHECK(spectrum.lambda_min_upper >= 0.0);
            CHECK(spectrum.max_diagonal == 4.0);
            const gpr_test::CertificateGapEnvelope envelope =
                gpr_test::certificateGapEnvelope(
                    spectrum, basis.borderedAssemblyErrorForTesting());
            INFO("assembly " << basis.borderedAssemblyErrorForTesting());
            CHECK(gpr_test::envelopeContains(
                envelope, gpr_test::toEnvelope(hi) + gpr_test::toEnvelope(lo)));
            // The assembly bound alone is the floor the residual bounds add to.
            const Work assembly = Work(std::nextafter(
                2.0 * eta, std::numeric_limits<double>::infinity()));
            CHECK(eps_k > assembly);
        }

        TEST_CASE(
            "Gram residual bound is positive where the computed residual "
            "cancels",
            "[hssvd][variance][enclosure]")
        {
            using Work = gpr::extended::WorkingReal;
            using Matrix = Eigen::Matrix<Work, 1, 1>;
            // (a + b + c) - (a + b) with c below the working spacing of a + b:
            // the sum drops c, so the computed residual is exactly 0 in both
            // working types while the exact residual is c. b is below the
            // spacing of a in the x87 type and held in the low limb of the
            // double-double, so a + b is the same sum on both sides in either
            // type.
            const Work a(1.0);
            const Work b(std::ldexp(1.0, -120));
            const Work c(std::ldexp(1.0, -240));
            const Work computed = ((a + b) + c) - (a + b);
            REQUIRE(computed == Work(0));
            const Matrix computed_residual = Matrix::Constant(computed);
            // Exact terms: a + b + c - a - b, so the absolute sum is 2a + 2b +
            // c.
            const Matrix abs_terms =
                Matrix::Constant(Work(2) * a + Work(2) * b + c);
            // The depth of the entry: two sums, the third sum and the
            // subtraction.
            const long long entry_ops = 3;

            // A bound that scales the computed norm alone is 0 and below c.
            CHECK(gpr::extended::directedUpperBound<Work>(
                      computed_residual.norm(), 1 + 2) == Work(0));
            const Work bound = gpr::extended::frobeniusResidualUpperBound<Work>(
                computed_residual, abs_terms, entry_ops);
            CHECK(bound > c);
            // The head is 0, so the bound is the tail gamma_3 (2a + 2b + c),
            // pushed up by a few working units for its own rounding: at least
            // that, exactly, and within 2^-50 of it.
            using gpr_test::EnvelopeReal;
            const EnvelopeReal u = gpr_test::workingUnitRoundoff<Work>();
            const EnvelopeReal terms = EnvelopeReal(2) +
                                       gpr_test::toEnvelope(b) * 2 +
                                       gpr_test::toEnvelope(c);
            const EnvelopeReal tail = EnvelopeReal(3) * u * terms;
            const EnvelopeReal bound_exact = gpr_test::toEnvelope(bound);
            CHECK(gpr_test::envelopeLessEqual(tail, bound_exact));
            CHECK(gpr_test::envelopeLessEqual(
                bound_exact,
                tail * (EnvelopeReal(1) +
                        gpr_test::toEnvelope(std::ldexp(1.0, -50)))));
        }

        namespace {
        template <typename Work>
        Eigen::Matrix<Work, Eigen::Dynamic, 1> workColumn(
            std::initializer_list<double> values)
        {
            Eigen::Matrix<Work, Eigen::Dynamic, 1> column(
                static_cast<Eigen::Index>(values.size()));
            Eigen::Index row = 0;
            for (const double value: values)
                column(row++) = Work(value);
            return column;
        }

        // The head of the residual bound alone: with A = 0 the bound is on
        // ||M||_F.
        template <typename Work>
        Work residualHeadBound(
            const Eigen::Matrix<Work, Eigen::Dynamic, 1>& computed)
        {
            const Eigen::Matrix<Work, Eigen::Dynamic, 1> zero =
                Eigen::Matrix<Work, Eigen::Dynamic, 1>::Zero(computed.size());
            return gpr::extended::frobeniusResidualUpperBound<Work>(computed,
                                                                    zero, 1);
        }
        }  // namespace

        // Squares of entries near 1e-200 underflow the binary64 range that a
        // double-double has, so an unscaled norm of a nonzero residual was
        // exactly 0 and the bound certified nothing. Every reference norm below
        // is exact in the working type: k d for k^2 copies of d (the product of
        // d and a small integer is exact in both types), a Pythagorean triple
        // times a power of two, or a strict lower bound s for a norm whose
        // excess over s is below any working step at s, so bound > s is the
        // same as bound >= the norm.
        TEMPLATE_TEST_CASE(
            "Residual bound scales the norm of underflowing residuals",
            "[hssvd][variance][enclosure]", long double,
            gpr::extended::DoubleDouble)
        {
            using Work = TestType;
            const double tiny = std::numeric_limits<double>::denorm_min();

            SECTION("four entries of 1e-200")
            {
                const Work bound = residualHeadBound(
                    workColumn<Work>({1e-200, 1e-200, -1e-200, 1e-200}));
                const Work exact = Work(2) * Work(1e-200);
                CHECK(bound > Work(0));
                CHECK(bound >= exact);
                CHECK(bound <= exact * Work(1.0 + 1e-12));
            }
            SECTION("nine entries of 1e-300")
            {
                const Work bound = residualHeadBound(
                    workColumn<Work>({1e-300, 1e-300, 1e-300, 1e-300, 1e-300,
                                      1e-300, 1e-300, 1e-300, -1e-300}));
                const Work exact = Work(3) * Work(1e-300);
                CHECK(bound > Work(0));
                CHECK(bound >= exact);
                CHECK(bound <= exact * Work(1.0 + 1e-6));
            }
            SECTION("subnormal entries")
            {
                const Work triple = residualHeadBound(
                    workColumn<Work>({3.0 * tiny, -4.0 * tiny}));
                CHECK(triple > Work(0));
                CHECK(triple >= Work(5.0 * tiny));
                CHECK(triple <= Work(std::ldexp(1.0, -1020)));
                const Work smallest =
                    residualHeadBound(workColumn<Work>({0.0, tiny, 0.0}));
                CHECK(smallest > Work(0));
                CHECK(smallest >= Work(tiny));
            }
            SECTION("mixed magnitudes")
            {
                // 3, 4 and 12 times 2^-700: the norm is 13 2^-700.
                const double s = std::ldexp(1.0, -700);
                const Work triple = residualHeadBound(
                    workColumn<Work>({3.0 * s, 0.0, -4.0 * s, 12.0 * s}));
                CHECK(triple >= Work(13.0 * s));
                CHECK(triple <= Work(13.0 * s) * Work(1.0 + 1e-12));
                // 1 with entries whose squares are below any step at 1.
                const Work unit = residualHeadBound(
                    workColumn<Work>({1e-300, 1.0, 1e-200, tiny}));
                CHECK(unit > Work(1));
                // 3 2^500 and 4 2^500 with small entries scaled down by 2^-501.
                const double big = std::ldexp(1.0, 500);
                const Work large = residualHeadBound(workColumn<Work>(
                    {3.0 * big, 1e-300, -4.0 * big, tiny, 1e-30}));
                CHECK(large > Work(5.0 * big));
                CHECK(gpr::extended::workingFinite(large));
                // A subnormal next to a normal tiny entry: the norm exceeds
                // 1e-300.
                const Work low = residualHeadBound(
                    workColumn<Work>({tiny, 1e-300, 3.0 * tiny}));
                CHECK(low > Work(1e-300));
            }
            SECTION("cancelled residual with tiny absolute terms")
            {
                // M cancelled to 0. The exact residual is bounded by gamma_m
                // ||A||, so the bound is at least m u ||A|| and is never 0.
                using Prec = gpr::extended::WorkingPrecision<Work>;
                const long long entry_ops = 3;
                for (const double a: {1e-200, 1e-300, 7.0 * tiny}) {
                    const Eigen::Matrix<Work, Eigen::Dynamic, 1> zero =
                        Eigen::Matrix<Work, Eigen::Dynamic, 1>::Zero(2);
                    const Eigen::Matrix<Work, Eigen::Dynamic, 1> abs_terms =
                        workColumn<Work>({a, 0.0});
                    const Work bound =
                        gpr::extended::frobeniusResidualUpperBound<Work>(
                            zero, abs_terms, entry_ops);
                    CHECK(bound > Work(0));
                    const Work floor = Work(static_cast<double>(entry_ops)) *
                                       Prec::unitRoundoff();
                    CHECK(bound >= floor * Work(a));
                }
            }
            SECTION("entries in the normal range keep the unscaled bound")
            {
                const Eigen::Matrix<Work, Eigen::Dynamic, 1> computed =
                    workColumn<Work>({0.25, -1.5, 3.0});
                const Eigen::Matrix<Work, Eigen::Dynamic, 1> abs_terms =
                    workColumn<Work>({1.0, 2.0, 4.0});
                using Prec = gpr::extended::WorkingPrecision<Work>;
                const long long norm_ops = 3 + 2;
                const Work u = Prec::unitRoundoff();
                const Work m(5.0);
                const Work gamma = (m * u) / (Work(1) - m * u);
                const Work head = gpr::extended::directedUpperBound<Work>(
                    Work(computed.norm()), norm_ops);
                const Work tail = gpr::extended::directedUpperBound<Work>(
                    gamma * Work(abs_terms.norm()), 3 + norm_ops + 5 + 1);
                CHECK(gpr::extended::frobeniusResidualUpperBound<Work>(
                          computed, abs_terms, 5) ==
                      gpr::extended::directedUpperBound<Work>(head + tail, 1));
            }
        }

        TEST_CASE("Design variance accumulates in the working type",
                  "[hssvd][variance][enclosure]")
        {
            CHECK(gpr::StableBasisND::designVarianceWorkingDigitsForTesting() ==
                  std::numeric_limits<gpr::extended::WorkingReal>::digits);
        }

        TEST_CASE("Schur diagonal floors only what the enclosure cannot refute",
                  "[hssvd][variance][enclosure][nonnegative]")
        {
            const double inf = std::numeric_limits<double>::infinity();
            gpr::StableBasisND basis;
            basis.factorizeKernel(Eigen::MatrixXd::Ones(1, 1), 0.0, 0.0);
            REQUIRE(basis.supportsBorderedVarianceInterval());
            const Eigen::MatrixXd cross = Eigen::MatrixXd::Ones(1, 3);
            gpr::StableBasisND::resetSchurFloorTotals();

            // prior - 1/(1 + sigma2) = prior - 0.5 for sigma2 = 1. Entry 0 is
            // exactly zero in exact arithmetic and a computed -2^-60 is
            // roundoff. Entry 1 is really -0.25. Entry 2 is nonnegative and
            // must pass through untouched.
            Eigen::VectorXd prior(3);
            prior << 0.5, 0.25, 0.75;
            Eigen::VectorXd value(3);
            value << -std::ldexp(1.0, -60), -0.25, 0.25;
            const auto report =
                basis.floorCertifiedSchurDiagonal(cross, prior, 1.0, value);
            CHECK(report.floored == 1);
            CHECK(report.proven_negative == 1);
            CHECK(report.uncertified == 0);
            CHECK(value(0) == 0.0);
            CHECK(value(1) == inf);
            CHECK(value(2) == 0.25);

            const auto totals = gpr::StableBasisND::schurFloorTotals();
            CHECK(totals.floored == 1);
            CHECK(totals.proven_negative == 1);
            CHECK(totals.uncertified == 0);

            // Nonnegative entries never reach the enclosure, so a nonfinite
            // noise cannot disturb them.
            Eigen::VectorXd clean(3);
            clean << 0.0, 1.0, 2.0;
            const auto untouched = basis.floorCertifiedSchurDiagonal(
                cross, prior, std::numeric_limits<double>::quiet_NaN(), clean);
            CHECK(untouched.floored == 0);
            CHECK(untouched.proven_negative == 0);
            CHECK(untouched.uncertified == 0);
            CHECK(clean(0) == 0.0);
            CHECK(clean(1) == 1.0);
            CHECK(clean(2) == 2.0);

            // A NaN is not nonnegative: it is never reported as zero.
            Eigen::VectorXd bad(3);
            bad << std::numeric_limits<double>::quiet_NaN(), -inf, 1.0;
            const auto nonfinite =
                basis.floorCertifiedSchurDiagonal(cross, prior, 1.0, bad);
            CHECK(nonfinite.uncertified == 2);
            CHECK(bad(0) == inf);
            CHECK(bad(1) == inf);
            CHECK(bad(2) == 1.0);

            // A noise the factor cannot certify leaves a negative value
            // unfloored.
            Eigen::VectorXd negative(3);
            negative << -1e-18, -1e-18, -1e-18;
            const auto bad_noise = basis.floorCertifiedSchurDiagonal(
                cross, prior, std::numeric_limits<double>::quiet_NaN(),
                negative);
            CHECK(bad_noise.floored == 0);
            CHECK(bad_noise.uncertified == 3);
            CHECK(negative(0) == inf);
            CHECK_THROWS_AS(
                basis.floorCertifiedSchurDiagonal(Eigen::MatrixXd::Ones(1, 2),
                                                  prior, 1.0, negative),
                std::invalid_argument);
        }

        TEST_CASE("Schur diagonal floors only when the enclosure contains zero",
                  "[hssvd][variance][enclosure][nonnegative]")
        {
            const double inf = std::numeric_limits<double>::infinity();
            gpr::StableBasisND basis;
            basis.factorizeKernel(Eigen::MatrixXd::Ones(1, 1), 0.0, 0.0);
            REQUIRE(basis.supportsBorderedVarianceInterval());
            const Eigen::MatrixXd cross = Eigen::MatrixXd::Ones(1, 3);
            gpr::StableBasisND::resetSchurFloorTotals();

            // The exact Schur values are prior - 1/2 = 0, -1/4 and 3/2 at
            // sigma2 = 1. Entry 0 has an enclosure around 0 and is floored.
            // Entry 1 has an enclosure wholly below 0 and is an error, +inf.
            // Entry 2 has an enclosure wholly above 0, which proves the true
            // value positive, so a negative computed value is raised to the
            // lower endpoint. It used to be left at -0.5.
            Eigen::VectorXd prior(3);
            prior << 0.5, 0.25, 2.0;
            Eigen::VectorXd value(3);
            value << -std::ldexp(1.0, -60), -0.25, -0.5;
            const auto enclosure = basis.noisyBorderedVarianceIntervals(
                cross.col(2), prior.tail(1), 1.0,
                gpr::BorderedSchurSign::PreserveSigned);
            REQUIRE(enclosure.size() == 1);
            REQUIRE(enclosure[0].lower > 0.0);
            REQUIRE(enclosure[0].lower <= 1.5);
            const auto report =
                basis.floorCertifiedSchurDiagonal(cross, prior, 1.0, value);
            CHECK(report.floored == 1);
            CHECK(report.proven_negative == 1);
            CHECK(report.uncertified == 0);
            CHECK(report.raised == 1);
            CHECK(value(0) == 0.0);
            CHECK(value(1) == inf);
            CHECK(value(2) == enclosure[0].lower);

            const auto totals = gpr::StableBasisND::schurFloorTotals();
            CHECK(totals.floored == 1);
            CHECK(totals.proven_negative == 1);
            CHECK(totals.uncertified == 0);
            CHECK(totals.raised == 1);
        }

        // The cancellation the floor exists for, with a true value the
        // enclosure proves positive: K = [1], k* = [1], prior 1 and sigma2 =
        // 1e-17 give an exact Schur value 1 - 1/(1 + 1e-17), about 1e-17, below
        // the binary64 rounding of 1 - 1/(1 + sigma2), which comes out as
        // -2^-53. The working-type enclosure is about [3e-18, 1.7e-17], wholly
        // positive, so the entry is raised to its lower endpoint.
        TEST_CASE("Schur diagonal never returns a negative variance",
                  "[hssvd][variance][enclosure][nonnegative]")
        {
            gpr::StableBasisND basis;
            basis.factorizeKernel(Eigen::MatrixXd::Ones(1, 1), 0.0, 0.0);
            REQUIRE(basis.supportsBorderedVarianceInterval());
            const Eigen::MatrixXd cross = Eigen::MatrixXd::Ones(1, 1);
            const Eigen::VectorXd prior = Eigen::VectorXd::Ones(1);
            const double sigma2 = 1e-17;
            const auto enclosure = basis.noisyBorderedVarianceIntervals(
                cross, prior, sigma2, gpr::BorderedSchurSign::PreserveSigned);
            REQUIRE(enclosure.size() == 1);
            INFO(std::setprecision(17) << "enclosure [" << enclosure[0].lower
                                       << ", " << enclosure[0].upper << "]");
            REQUIRE(enclosure[0].lower > 0.0);
            REQUIRE(enclosure[0].upper < 1e-16);

            gpr::StableBasisND::resetSchurFloorTotals();
            Eigen::VectorXd value(1);
            value << -std::ldexp(1.0, -53);
            const auto report =
                basis.floorCertifiedSchurDiagonal(cross, prior, sigma2, value);
            CHECK(report.raised == 1);
            CHECK(report.floored + report.proven_negative +
                      report.uncertified ==
                  0);
            CHECK(value(0) > 0.0);
            CHECK(value(0) == enclosure[0].lower);
            CHECK(gpr::StableBasisND::schurFloorTotals().raised == 1);
        }

        TEST_CASE(
            "Schur diagonal without an exact-kernel enclosure is not floored",
            "[hssvd][variance][enclosure][nonnegative]")
        {
            const double inf = std::numeric_limits<double>::infinity();
            Eigen::MatrixXd X(10, 2);
            for (int i = 0; i < 10; ++i) {
                X(i, 0) = -1.0 + 0.22 * i;
                X(i, 1) = 0.5 * std::cos(0.4 * i);
            }
            gpr::StableBasisND cart;
            cart.factorize(X, Eigen::VectorXd::Constant(2, 0.8), 1.0, 4, false,
                           0.2);
            REQUIRE_FALSE(cart.supportsBorderedVarianceInterval());
            const Eigen::MatrixXd K = cart.reconstructKernel(false);
            Eigen::VectorXd prior = K.diagonal().head(2);
            Eigen::VectorXd value(2);
            value << -1e-18, 0.5;
            const auto report = cart.floorCertifiedSchurDiagonal(
                K.leftCols(2), prior, 1e-4, value);
            CHECK(report.floored == 0);
            CHECK(report.uncertified == 1);
            CHECK(value(0) == inf);
            CHECK(value(1) == 0.5);
        }

        TEST_CASE(
            "Latent variance floor separates roundoff from real negativity",
            "[hssvd][variance][nonnegative]")
        {
            using gpr::StableBasisND;
            const double inf = std::numeric_limits<double>::infinity();
            StableBasisND::resetSchurFloorTotals();

            CHECK(StableBasisND::floorLatentVariance(0.25, 1e-3, nullptr) ==
                  0.25);
            CHECK(StableBasisND::floorLatentVariance(0.0, 1e-3, nullptr) ==
                  0.0);
            CHECK(StableBasisND::floorLatentVariance(-1e-17, 1e-16, nullptr) ==
                  0.0);
            // The boundary is inclusive: -bound + bound is zero.
            CHECK(StableBasisND::floorLatentVariance(-1e-16, 1e-16, nullptr) ==
                  0.0);
            CHECK(StableBasisND::floorLatentVariance(-1e-3, 1e-16, nullptr) ==
                  inf);
            CHECK(StableBasisND::floorLatentVariance(-1e-17, inf, nullptr) ==
                  inf);
            CHECK(StableBasisND::floorLatentVariance(inf, 1e-16, nullptr) ==
                  inf);
            StableBasisND::SchurFloorReport local;
            StableBasisND::floorLatentVariance(-1e-3, 1e-16, &local);
            CHECK(local.proven_negative == 1);
            CHECK(local.floored == 0);

            // A NaN is not a variance and a negative or NaN bound certifies
            // nothing: each is +inf and uncertified. A NaN used to come back as
            // NaN and a negative bound to count as proven negative.
            const double nan = std::numeric_limits<double>::quiet_NaN();
            StableBasisND::SchurFloorReport failed;
            CHECK(StableBasisND::floorLatentVariance(nan, 1e-16, &failed) ==
                  inf);
            CHECK(StableBasisND::floorLatentVariance(-inf, 1e-16, &failed) ==
                  inf);
            CHECK(StableBasisND::floorLatentVariance(-1e-17, -1.0, &failed) ==
                  inf);
            CHECK(StableBasisND::floorLatentVariance(-1e-17, nan, &failed) ==
                  inf);
            CHECK(failed.uncertified == 4);
            CHECK(failed.proven_negative == 0);
            CHECK(failed.floored == 0);
            // A nonnegative value needs no bound, so an invalid one does not
            // touch it.
            CHECK(StableBasisND::floorLatentVariance(0.25, -1.0, nullptr) ==
                  0.25);
            CHECK(StableBasisND::floorLatentVariance(0.25, nan, nullptr) ==
                  0.25);

            const auto totals = StableBasisND::schurFloorTotals();
            CHECK(totals.floored == 2);
            CHECK(totals.proven_negative == 2);
            CHECK(totals.uncertified == 5);
            CHECK(totals.raised == 0);

            // The bound of a real training row, pinned per row. The x87 long
            // double and double-double working types give the same binary64 for
            // every row but one: row 6 lies within a double-double rounding of
            // a binary64 step, so it is one step lower with double-double. The
            // pin follows the working type the build selected; a binary128 long
            // double has no derived pin for row 6 and must give one of the two.
            using Work = gpr::extended::WorkingReal;
            constexpr bool kDoubleDoubleWork =
                std::is_same_v<Work, gpr::extended::DoubleDouble>;
            constexpr bool kPinnedWork =
                kDoubleDoubleWork || std::numeric_limits<Work>::digits == 64;
            constexpr double kLatentRow6DoubleDouble = 0x1.92a85519efa69p-70;
            constexpr double kLatentRow6X87 = 0x1.92a85519efa6ap-70;
            constexpr double kLatentRow6 =
                kDoubleDoubleWork ? kLatentRow6DoubleDouble : kLatentRow6X87;
            const double kLatentBounds[] = {
                0x1.92a892f124aafp-70, 0x1.92a871c24cdecp-70,
                0x1.92a85747b7821p-70, 0x1.92a85b1ed9ec3p-70,
                0x1.92a86d9850f41p-70, 0x1.92a868ad2a5ccp-70,
                kLatentRow6,           0x1.92a855a8b0d76p-70,
                0x1.92a86fa180fe5p-70, 0x1.92a88f5912bdfp-70};
            Eigen::MatrixXd X(10, 2);
            for (int i = 0; i < 10; ++i) {
                X(i, 0) = -1.0 + 0.22 * i;
                X(i, 1) = 0.5 * std::cos(0.4 * i);
            }
            REQUIRE(X.rows() == 10);
            StableBasisND cart;
            cart.factorize(X, Eigen::VectorXd::Constant(2, 0.8), 1.0, 4, false,
                           0.2);
            for (Eigen::Index row = 0; row < X.rows(); ++row) {
                const double bound =
                    cart.trainingRowLatentErrorBound(row, 1e-6);
                INFO("row = " << row);
                if (row == 6 && !kPinnedWork)
                    CHECK((bound == kLatentRow6DoubleDouble ||
                           bound == kLatentRow6X87));
                else
                    CHECK(bound == kLatentBounds[row]);
            }
            CHECK(cart.trainingRowLatentErrorBound(-1, 1e-6) == inf);
            CHECK(cart.trainingRowLatentErrorBound(X.rows(), 1e-6) == inf);
            CHECK(cart.trainingRowLatentErrorBound(0, 0.0) == inf);
        }

        // The condition floor is a lower limit on the noise, so it is stored
        // rounded up. Each case is from
        // scripts/derive_condition_floor_reference.py, which evaluates f = (n
        // eps s2_max - s2_min)/(1 - n eps) exactly in rational arithmetic:
        // exact_up is the smallest binary64 not below f, directed is what the
        // directed evaluation stores, nearest is the earlier round-to-nearest
        // evaluation, which falls below exact_up in every case.
        TEST_CASE("Condition floor is rounded up to the exact value",
                  "[hssvd][variance][floor]")
        {
            struct FloorCase {
                std::vector<double> singular_values;
                Eigen::Index nobs;
                double exact_up;
                double directed;
                double nearest;
            };
            const std::vector<FloorCase> cases = {
                {{0x1.c33a583504c3cp-2},
                 4,
                 0x1.8dab500b729aap-53,
                 0x1.8dab500b729aap-53,
                 0x1.8dab500b729a9p-53},
                {{0x1.c88467be4aeb6p+0, 0x1.764819c1f19cbp-2},
                 40,
                 0x1.fccef9caaac21p-46,
                 0x1.fccef9caaac21p-46,
                 0x1.fccef9caaac20p-46},
                {{0x1.6d4246492be22p+1, 0x1.f4f1b2c109597p+0,
                  0x1.d0de0d8143b6fp+0, 0x1.acbb8c862b658p-30},
                 4,
                 0x1.047c96ad41db4p-47,
                 0x1.047c96ad41db5p-47,
                 0x1.047c96ad41db3p-47},
                {{0x1.0d7491d7d2317p+1, 0x1.65b2baec0a29ap+0,
                  0x1.a30f514a2ee09p-28},
                 3,
                 0x1.a41151140eb15p-49,
                 0x1.a41151140eb16p-49,
                 0x1.a41151140eb14p-49},
                {{0x1.d97bd59056820p+0, 0x1.8ed23fbdaa7dcp+0,
                  0x1.df12d465b8d3ep-1, 0x1.4842ec03ba56bp-30},
                 4,
                 0x1.b5a8ce195c41ep-49,
                 0x1.b5a8ce195c41ep-49,
                 0x1.b5a8ce195c41dp-49},
                {{0x1.e850450c581bbp+0, 0x1.1794b2c898faap+0},
                 40,
                 0x1.2313aa213736fp-45,
                 0x1.2313aa2137370p-45,
                 0x1.2313aa213736ep-45},
            };
            for (const FloorCase& c: cases) {
                Eigen::VectorXd sr(
                    static_cast<Eigen::Index>(c.singular_values.size()));
                for (Eigen::Index i = 0; i < sr.size(); ++i)
                    sr(i) = c.singular_values[static_cast<std::size_t>(i)];
                INFO("n = " << c.nobs << ", rank = " << sr.size());
                const double stored =
                    gpr::StableBasisND::conditionFlooredSigma2ForTesting(
                        sr, 0.0, c.nobs);
                CHECK(stored == c.directed);
                CHECK(stored >= c.exact_up);
                CHECK(c.nearest < c.exact_up);
            }
        }

        // The operations a term of the latent variance eta2 - eta2^2 q passes
        // through, counted by hand from the caller's binary64 expression
        //   q = w_c + sum_k psi_k^2 (1/(s_k^2 + eta2) - w_c)
        // without reading the implementation: a term has six (s_k^2, + eta2,
        // the reciprocal, - w_c, psi_k^2, the product), the rank terms are
        // added in some order, which puts at most rank - 1 additions on any
        // term, then + w_c, eta2 * eta2, the product with q and the subtraction
        // from eta2 add four.
        TEST_CASE("Latent error bound counts the operation depth by hand",
                  "[hssvd][variance][floor]")
        {
            using gpr::StableBasisND;
            CHECK(StableBasisND::latentVarianceOperationDepthForTesting(0) ==
                  10);
            CHECK(StableBasisND::latentVarianceOperationDepthForTesting(1) ==
                  10);
            CHECK(StableBasisND::latentVarianceOperationDepthForTesting(2) ==
                  11);
            CHECK(StableBasisND::latentVarianceOperationDepthForTesting(3) ==
                  12);
            CHECK(StableBasisND::latentVarianceOperationDepthForTesting(4) ==
                  13);
            CHECK(StableBasisND::latentVarianceOperationDepthForTesting(10) ==
                  19);
            CHECK(StableBasisND::latentVarianceOperationDepthForTesting(100) ==
                  109);

            // Summing rank terms over a process grid of g columns: each column
            // adds its ceil(rank / g) terms in order, which is ceil(rank / g) -
            // 1 additions, then the g partial sums combine in a tree of
            // ceil(log2 g) levels. The deepest layout is one column, rank - 1,
            // so the depth above bounds every grid and every thread split, and
            // does not depend on either.
            for (long long rank: {1LL, 2LL, 3LL, 7LL, 16LL, 100LL}) {
                long long deepest = 0;
                for (long long grid = 1; grid <= rank; ++grid) {
                    const long long local = (rank + grid - 1) / grid - 1;
                    long long levels = 0;
                    while ((1LL << levels) < grid)
                        ++levels;
                    deepest = std::max(deepest, local + levels);
                }
                INFO("rank = " << rank);
                CHECK(deepest == rank - 1);
                CHECK(StableBasisND::latentVarianceOperationDepthForTesting(
                          rank) == 6 + deepest + 4);
            }
        }

        // The bound of a real training row against the hand count, evaluated in
        // binary128 from the binary64 inputs: gamma over the depth 6 + (rank -
        // 1) + 4 in binary64 units, times the magnitude eta + eta^2 sum of the
        // terms, plus eta (|psi_row|^2 - 1) when the retained row is longer
        // than 1. The bound the basis returns is at least that and within 2^-44
        // of it, which covers the working-type rounding it is pushed up by and
        // the final round-up to binary64, and leaves no room for a depth one
        // off. The length term adds the rounding of |psi_row|^2 the basis
        // compares with 1.
        TEST_CASE(
            "Latent error bound is the hand-counted gamma times the magnitude",
            "[hssvd][variance][floor]")
        {
            using gpr_test::EnvelopeReal;
            using gpr_test::toEnvelope;
            Eigen::MatrixXd X(10, 2);
            for (int i = 0; i < 10; ++i) {
                X(i, 0) = -1.0 + 0.22 * i;
                X(i, 1) = 0.5 * std::cos(0.4 * i);
            }
            gpr::StableBasisND cart;
            cart.factorize(X, Eigen::VectorXd::Constant(2, 0.8), 1.0, 4, false,
                           0.2);
            const Eigen::MatrixXd& psi = cart.leftSingularVectors();
            const Eigen::VectorXd& sr = cart.singularValues();
            const long long rank = psi.cols();
            const double eta = 1e-6;
            const EnvelopeReal eta2 = toEnvelope(eta);
            const EnvelopeReal complement =
                toEnvelope(cart.covarianceComplementWeight(eta));
            const EnvelopeReal order =
                toEnvelope(static_cast<double>(6 + (rank - 1) + 4));
            const EnvelopeReal unit = toEnvelope(std::ldexp(1.0, -53));
            const EnvelopeReal gamma =
                (order * unit) / (EnvelopeReal(1) - order * unit);
            const EnvelopeReal widen = toEnvelope(std::ldexp(1.0, -44));
            // The basis rounds |psi_row|^2 up over 2 rank + 2 operations before
            // it compares it with 1, which can add eta times that many working
            // units.
            const EnvelopeReal length_slack =
                eta2 *
                toEnvelope(static_cast<double>(4 * (2 * rank + 2) + 16)) *
                gpr_test::workingUnitRoundoff<gpr::extended::WorkingReal>();
            for (Eigen::Index row = 0; row < psi.rows(); ++row) {
                EnvelopeReal sum = complement;
                EnvelopeReal row_norm2 = 0;
                for (Eigen::Index k = 0; k < psi.cols(); ++k) {
                    const EnvelopeReal p = toEnvelope(psi(row, k));
                    const EnvelopeReal s = toEnvelope(sr(k));
                    const EnvelopeReal p2 = p * p;
                    sum += p2 * (EnvelopeReal(1) / (s * s + eta2) + complement);
                    row_norm2 += p2;
                }
                EnvelopeReal bound = gamma * (eta2 + eta2 * eta2 * sum);
                if (!gpr_test::envelopeLessEqual(row_norm2, EnvelopeReal(1)))
                    bound += eta2 * (row_norm2 - EnvelopeReal(1));
                const EnvelopeReal actual =
                    toEnvelope(cart.trainingRowLatentErrorBound(row, eta));
                INFO("row = " << row << std::setprecision(17) << ", bound "
                              << static_cast<double>(actual) << ", hand count "
                              << static_cast<double>(bound));
                CHECK(gpr_test::envelopeLessEqual(
                    bound * (EnvelopeReal(1) - widen), actual));
                CHECK(gpr_test::envelopeLessEqual(
                    actual, bound * (EnvelopeReal(1) + widen) + length_slack));
            }
        }

        // An underflowed product is bounded on the side of its sign. The exact
        // product of two positive numbers is positive, so the lower bound is 0
        // and not -DBL_TRUE_MIN, and the exact product of a negative pair with
        // a positive one is negative, so the upper bound is 0 and not
        // +DBL_TRUE_MIN.
        TEST_CASE("Outward product rounds underflow outward for both signs",
                  "[hssvd][variance][enclosure]")
        {
            using gpr::extended::outwardProduct;
            const double tiny = std::numeric_limits<double>::denorm_min();
            double down = 1.0;
            double up = 1.0;

            outwardProduct(1e-200, 1e-200, down, up);
            CHECK(down == 0.0);
            CHECK(up == tiny);
            outwardProduct(-1e-200, -1e-200, down, up);
            CHECK(down == 0.0);
            CHECK(up == tiny);
            outwardProduct(-1e-200, 1e-200, down, up);
            CHECK(down == -tiny);
            CHECK(up == 0.0);
            outwardProduct(1e-200, -1e-200, down, up);
            CHECK(down == -tiny);
            CHECK(up == 0.0);

            // A subnormal product that did not underflow to zero steps outward
            // and stays on its side of zero.
            outwardProduct(3e-160, 1e-160, down, up);
            const double product = 3e-160 * 1e-160;
            REQUIRE(product > 0.0);
            CHECK(down == std::nextafter(product, 0.0));
            CHECK(up == std::nextafter(product, 1.0));
            outwardProduct(-3e-160, 1e-160, down, up);
            CHECK(down == std::nextafter(-product, -1.0));
            CHECK(up == std::nextafter(-product, 0.0));

            // The ordinary range is unchanged: exact products stay exact.
            outwardProduct(0.5, 0.25, down, up);
            CHECK(down == 0.125);
            CHECK(up == 0.125);
        }

#if defined(__SIZEOF_FLOAT128__) || LDBL_MANT_DIG == 113
        namespace {

// Holds every product of two binary64 values exactly (106 bits, exponents
// down to -2148), every sum whose operands are within 58 binades, and the
// product of a quotient bound with its divisor. Exact values are compared
// through gpr_test::exactCompare, never with a relational operator.
#if defined(__SIZEOF_FLOAT128__)
        using ExactReal = __float128;
#else
        using ExactReal = long double;
#endif

        double exactDown(ExactReal exact)
        {
            double r = static_cast<double>(exact);
            if (gpr_test::exactLess(exact, static_cast<ExactReal>(r)))
                r = std::nextafter(r, -std::numeric_limits<double>::infinity());
            return r;
        }

        double exactUp(ExactReal exact)
        {
            double r = static_cast<double>(exact);
            if (gpr_test::exactLess(static_cast<ExactReal>(r), exact))
                r = std::nextafter(r, std::numeric_limits<double>::infinity());
            return r;
        }

        // Correctly directed a + b for finite operands.
        void exactSum(double a, double b, double& down, double& up)
        {
            double big = a, small = b;
            if (std::fabs(small) > std::fabs(big)) std::swap(big, small);
            if (small == 0.0 || std::ilogb(big) - std::ilogb(small) <= 58) {
                const ExactReal exact =
                    static_cast<ExactReal>(big) + static_cast<ExactReal>(small);
                down = exactDown(exact);
                up = exactUp(exact);
                return;
            }
            // small is below 2^-58 of big, so the sum lies strictly between big
            // and its neighbour on the side of small.
            const double inf = std::numeric_limits<double>::infinity();
            down = small > 0.0 ? big : std::nextafter(big, -inf);
            up = small > 0.0 ? std::nextafter(big, inf) : big;
        }

        const std::vector<double>& directedEdgeValues()
        {
            static const std::vector<double> values = [] {
                const double inf = std::numeric_limits<double>::infinity();
                const double big = std::numeric_limits<double>::max();
                const double tiny = std::numeric_limits<double>::denorm_min();
                const double normal = std::numeric_limits<double>::min();
                const std::vector<double> positive = {
                    tiny,        3.0 * tiny, 0x1.8p-1050,   normal,
                    0x1.8p-1022, 0x1p-960,   1e-200,        3e-160,
                    1.0 / 3.0,   1.0,        1.0 + 0x1p-52, 3.0,
                    1e150,       1e200,      0.5 * big,     big,
                    inf};
                std::vector<double> out = {
                    0.0, -0.0, std::numeric_limits<double>::quiet_NaN()};
                for (const double v: positive) {
                    out.push_back(v);
                    out.push_back(-v);
                }
                return out;
            }();
            return values;
        }

        }  // namespace

        TEST_CASE(
            "StableBasisND: stable energy variance is finite and matches the "
            "extended-precision posterior",
            "[hssvd][variance][stable][accuracy]")
        {
            struct Case {
                int dim;
                int side;
                int degree;
            };
            for (const Case problem:
                 {Case{1, 24, 26}, Case{2, 6, 22}, Case{3, 4, 12}}) {
                DYNAMIC_SECTION("dim " << problem.dim)
                {
                    const StablePosteriorVarianceScope stable_variance;
                    std::mt19937 rng(7 + problem.dim);
                    const Eigen::MatrixXd X = jitteredCube(
                        problem.side, problem.dim, -1.8, 1.8, 0.12, rng);
                    const Eigen::MatrixXd Xq = jitteredCube(
                        problem.dim == 1 ? 40 : (problem.dim == 2 ? 7 : 4),
                        problem.dim, -2.2, 2.2, 0.35, rng);
                    gpr::StableBasisND basis;
                    basis.factorize(X,
                                    Eigen::VectorXd::Constant(problem.dim, EPS),
                                    ALPHA, problem.degree,
                                    /*gradient_enhanced=*/true);
                    REQUIRE(basis.hasCrossCovariance());
                    const double sigma2 = 1e-6;
                    const double noise = basis.conditionFlooredNoise(sigma2);
                    const Eigen::VectorXd y =
                        smoothObservations(basis.numObs());

                    const Eigen::MatrixXd A_E =
                        basis.energyDesignForTesting(Xq);
                    Eigen::VectorXd prior(A_E.rows());
                    for (Eigen::Index row = 0; row < A_E.rows(); ++row)
                        prior(row) = A_E.row(row).squaredNorm();
                    const ReferencePosterior reference = referencePosterior(
                        basis.trainingDesignForTesting(), A_E, prior, y, noise);

                    const Eigen::VectorXd variance =
                        basis.posteriorVarianceEnergy(Xq, sigma2);
                    const Eigen::VectorXd mean = basis.posteriorMeanEnergy(
                        Xq, basis.solveNoisy(y, sigma2));
                    REQUIRE(variance.size() == Xq.rows());

                    const double roundoff =
                        designEntryRoundoff(problem.dim, problem.degree);
                    long double worst_variance = 0.0L;
                    int nan_rows = 0;
                    for (Eigen::Index row = 0; row < Xq.rows(); ++row) {
                        if (!std::isfinite(variance(row))) ++nan_rows;
                        worst_variance = std::max(
                            worst_variance,
                            std::abs(static_cast<long double>(variance(row)) -
                                     reference.variance(row)) /
                                (roundoff *
                                 std::max(reference.prior(row), 1.0L)));
                    }
                    CHECK(nan_rows == 0);
                    CHECK(variance.minCoeff() >= 0.0);
                    CHECK(worst_variance <= 1.0L);

                    // The mean error is the solve error of (K + noise I) alpha
                    // = y pushed through k*: the eigensolver backward error is
                    // nobs * eps relative to the largest eigenvalue, which the
                    // smallest shift `noise` amplifies by (s_max^2 +
                    // noise)/noise.
                    const Eigen::VectorXd alpha = basis.solveNoisy(y, sigma2);
                    const double s_max = basis.singularValues().maxCoeff();
                    const double condition = (s_max * s_max + noise) / noise;
                    const Eigen::MatrixXd cross =
                        A_E * basis.trainingDesignForTesting().transpose();
                    for (Eigen::Index row = 0; row < Xq.rows(); ++row) {
                        const long double tolerance =
                            static_cast<long double>(basis.numObs()) *
                            std::numeric_limits<double>::epsilon() * condition *
                            cross.row(row).norm() * alpha.norm();
                        CHECK(std::abs(static_cast<long double>(mean(row)) -
                                       reference.mean(row)) <= tolerance);
                    }
                }
            }
        }

        TEST_CASE(
            "StableBasisND: stable affine energy variance is finite and "
            "matches the "
            "extended-precision posterior",
            "[hssvd][variance][stable][affine][accuracy]")
        {
            const StablePosteriorVarianceScope stable_variance;
            constexpr int span_dim = 2;
            constexpr int descriptor_dim = 4;
            constexpr int degree = 18;
            Eigen::MatrixXd span(descriptor_dim, span_dim);
            span << 1.0, 0.1, -0.6, 0.9, 0.4, -0.5, 0.2, 0.3;
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(span);
            const Eigen::MatrixXd frame =
                qr.householderQ() *
                Eigen::MatrixXd::Identity(descriptor_dim, span_dim);

            std::mt19937 rng(11);
            const Eigen::MatrixXd coordinates =
                jitteredCube(4, span_dim, -1.3, 1.3, 0.1, rng);
            const Eigen::Index count = coordinates.rows();
            const Eigen::MatrixXd X = coordinates * frame.transpose();
            const Eigen::MatrixXd centered = X.rowwise() - X.colwise().mean();
            const Eigen::MatrixXd basis =
                gpr::StableBasisND::affineSpanBasis(centered);
            REQUIRE(basis.cols() == span_dim);
            Eigen::MatrixXd coords;
            Eigen::MatrixXd residuals;
            gpr::StableBasisND::projectToAffineSpan(centered, basis, coords,
                                                    residuals);

            std::vector<Eigen::MatrixXd> jac_tangent(
                static_cast<std::size_t>(count));
            std::vector<Eigen::MatrixXd> jac_normal(
                static_cast<std::size_t>(count));
            for (Eigen::Index i = 0; i < count; ++i) {
                Eigen::MatrixXd J(descriptor_dim, 2);
                J << 0.4 + 0.1 * i, -0.2, 0.3, 0.7 - 0.05 * i, -0.6 + 0.02 * i,
                    0.5, 0.2, -0.4 - 0.03 * i;
                jac_tangent[static_cast<std::size_t>(i)] =
                    basis.transpose() * J;
                jac_normal[static_cast<std::size_t>(i)] =
                    J - basis * basis.transpose() * J;
            }
            const double magnitude = 1.3;
            gpr::StableBasisND sb;
            sb.factorizeGPCartesianAffine(
                coords, Eigen::VectorXd::Constant(basis.cols(), 1.0), ALPHA,
                magnitude, degree, jac_tangent, jac_normal,
                /*component_major=*/false,
                /*sv_rtol=*/1e-13, /*sketch_size=*/0, /*n_power_iter=*/2,
                /*mode_prune_rtol=*/1e-13);
            REQUIRE(sb.hasCrossCovariance());

            // Queries sweep the distance from the span: on it, a fraction of
            // the length scale away, and several length scales away (the
            // exponentially small tail, where the represented mass is almost
            // nothing).
            Eigen::MatrixXd queries(24, descriptor_dim);
            std::uniform_real_distribution<double> within(-1.4, 1.4);
            for (Eigen::Index row = 0; row < queries.rows(); ++row) {
                const double distance =
                    row < 6 ? 0.0 : (row < 12 ? 0.3 : (row < 18 ? 1.0 : 2.5));
                Eigen::VectorXd offset = Eigen::VectorXd::Zero(descriptor_dim);
                Eigen::VectorXd direction(descriptor_dim);
                for (int axis = 0; axis < descriptor_dim; ++axis)
                    direction(axis) = within(rng);
                direction -= frame * (frame.transpose() * direction);
                direction.normalize();
                offset = distance * direction;
                Eigen::VectorXd along(span_dim);
                for (int axis = 0; axis < span_dim; ++axis)
                    along(axis) = within(rng);
                queries.row(row) = (frame * along + offset).transpose();
            }
            const Eigen::MatrixXd query_centered =
                queries.rowwise() - X.colwise().mean();
            Eigen::MatrixXd Uq;
            Eigen::MatrixXd Rq;
            gpr::StableBasisND::projectToAffineSpan(query_centered, basis, Uq,
                                                    Rq);

            const double sigma2 = 1e-6;
            const double noise = sb.conditionFlooredNoise(sigma2);
            Eigen::VectorXd kself;
            const Eigen::MatrixXd A_E =
                sb.affineEnergyDesignForTesting(Uq, Rq, kself);
            const Eigen::VectorXd y = smoothObservations(sb.numObs());
            const ReferencePosterior reference = referencePosterior(
                sb.trainingDesignForTesting(), A_E, kself, y, noise);
            const Eigen::VectorXd variance =
                sb.posteriorVarianceEnergyAffine(Uq, Rq, sigma2);
            REQUIRE(variance.size() == queries.rows());

            const double roundoff = designEntryRoundoff(span_dim, degree);
            int nan_rows = 0;
            long double worst = 0.0L;
            for (Eigen::Index row = 0; row < queries.rows(); ++row) {
                if (!std::isfinite(variance(row))) ++nan_rows;
                worst = std::max(
                    worst,
                    std::abs(static_cast<long double>(variance(row)) -
                             reference.variance(row)) /
                        (roundoff * std::max(reference.prior(row), 1.0L)));
            }
            CHECK(nan_rows == 0);
            CHECK(variance.minCoeff() >= 0.0);
            CHECK(worst <= 1.0L);
        }

        // A query on the affine span has a zero residual, so the energy-design
        // row is the span feature padded with exact zeros. Rounding that
        // feature's squared norm to the nearest binary64 lands below the
        // working norm, and the design variance then refuses the row. The prior
        // diagonal has to stay in the working type so every on-span batch is
        // finite.
        TEST_CASE(
            "StableBasisND: on-span affine batches keep a working prior "
            "diagonal",
            "[hssvd][variance][stable][affine][on-span]")
        {
            const StablePosteriorVarianceScope stable_variance;
            constexpr int span_dim = 2;
            constexpr int descriptor_dim = 4;
            constexpr int degree = 18;
            Eigen::MatrixXd span(descriptor_dim, span_dim);
            span << 1.0, 0.1, -0.6, 0.9, 0.4, -0.5, 0.2, 0.3;
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(span);
            const Eigen::MatrixXd frame =
                qr.householderQ() *
                Eigen::MatrixXd::Identity(descriptor_dim, span_dim);
            std::mt19937 rng(11);
            const Eigen::MatrixXd coordinates =
                jitteredCube(4, span_dim, -1.3, 1.3, 0.1, rng);
            const Eigen::Index count = coordinates.rows();
            const Eigen::MatrixXd X = coordinates * frame.transpose();
            const Eigen::MatrixXd centered = X.rowwise() - X.colwise().mean();
            const Eigen::MatrixXd basis =
                gpr::StableBasisND::affineSpanBasis(centered);
            REQUIRE(basis.cols() == span_dim);
            Eigen::MatrixXd coords;
            Eigen::MatrixXd training_residuals;
            gpr::StableBasisND::projectToAffineSpan(centered, basis, coords,
                                                    training_residuals);
            std::vector<Eigen::MatrixXd> jac_tangent(
                static_cast<std::size_t>(count));
            std::vector<Eigen::MatrixXd> jac_normal(
                static_cast<std::size_t>(count));
            for (Eigen::Index i = 0; i < count; ++i) {
                Eigen::MatrixXd J(descriptor_dim, 2);
                J << 0.4 + 0.1 * i, -0.2, 0.3, 0.7 - 0.05 * i, -0.6 + 0.02 * i,
                    0.5, 0.2, -0.4 - 0.03 * i;
                jac_tangent[static_cast<std::size_t>(i)] =
                    basis.transpose() * J;
                jac_normal[static_cast<std::size_t>(i)] =
                    J - basis * basis.transpose() * J;
            }
            gpr::StableBasisND sb;
            sb.factorizeGPCartesianAffine(
                coords, Eigen::VectorXd::Constant(basis.cols(), 1.0), ALPHA,
                1.3, degree, jac_tangent, jac_normal, /*component_major=*/false,
                /*sv_rtol=*/1e-13, /*sketch_size=*/0, /*n_power_iter=*/2,
                /*mode_prune_rtol=*/1e-13);
            REQUIRE(sb.hasCrossCovariance());
            const Eigen::Index features = sb.numBasis();
            const Eigen::Index residual_dim = jac_normal[0].rows();
            REQUIRE(features > 0);
            REQUIRE(residual_dim > 0);

            std::mt19937 batches(23);
            std::normal_distribution<double> normal;
            constexpr Eigen::Index queries = 16;
            constexpr int batch_count = 20;
            const double sigma2 = 1.0e-6;
            int rows_below_working_norm = 0;
            for (int batch = 0; batch < batch_count; ++batch) {
                Eigen::MatrixXd Uq(queries, span_dim);
                for (Eigen::Index row = 0; row < queries; ++row)
                    for (Eigen::Index col = 0; col < span_dim; ++col)
                        Uq(row, col) = normal(batches);
                const Eigen::MatrixXd Rq =
                    Eigen::MatrixXd::Zero(queries, residual_dim);
                Eigen::VectorXd kself_upper;
                const Eigen::MatrixXd design =
                    sb.affineEnergyDesignForTesting(Uq, Rq, kself_upper);
                REQUIRE(design.cols() > features);
                for (Eigen::Index row = 0; row < queries; ++row) {
                    gpr::linalg::ExactSum nearest;
                    for (Eigen::Index col = 0; col < features; ++col)
                        nearest.addProduct(design(row, col), design(row, col));
                    const auto working_norm =
                        design.row(row)
                            .cast<gpr::extended::WorkingReal>()
                            .squaredNorm();
                    if (!(static_cast<gpr::extended::WorkingReal>(
                              nearest.value()) >= working_norm))
                        ++rows_below_working_norm;
                }
                INFO("on-span batch " << batch);
                const Eigen::VectorXd variance =
                    sb.posteriorVarianceEnergyAffine(Uq, Rq, sigma2);
                REQUIRE(variance.size() == queries);
                CHECK(variance.allFinite());
                CHECK((variance.array() >= 0.0).all());
            }
            REQUIRE(rows_below_working_norm > 0);
        }

        TEST_CASE(
            "StableBasisND: stable mean and variance are the moments of one "
            "posterior when directions are discarded",
            "[hssvd][variance][stable][accuracy]")
        {
            // A kernel with the geometric spectrum 10^(-i/2). Truncating at a
            // relative singular value cutoff below the eigensolver's own floor
            // sqrt(gamma_n) discards directions below its resolution (a null
            // complement, dropped_s2_max == 0); a
            // cutoff of 1e-3 discards directions the solver does resolve
            // (dropped_s2_max > 0). In both cases the observed directions of
            // the posterior are the retained ones, and a query's
            // cross-covariance component along a discarded direction is
            // unresolved: it may neither shift the mean nor reduce the
            // variance.
            const StablePosteriorVarianceScope stable_variance;
            constexpr int order = 40;
            constexpr int queries = 6;
            std::mt19937 rng(5);
            std::normal_distribution<double> normal;
            Eigen::MatrixXd random(order, order);
            for (int row = 0; row < order; ++row)
                for (int col = 0; col < order; ++col)
                    random(row, col) = normal(rng);
            const Eigen::MatrixXd Q =
                Eigen::HouseholderQR<Eigen::MatrixXd>(random).householderQ() *
                Eigen::MatrixXd::Identity(order, order);
            Eigen::VectorXd spectrum(order);
            for (int i = 0; i < order; ++i)
                spectrum(i) = std::pow(10.0, -0.5 * i);
            Eigen::MatrixXd kernel = Q * spectrum.asDiagonal() * Q.transpose();
            kernel = 0.5 * (kernel + kernel.transpose());
            const Eigen::VectorXd y = smoothObservations(order);

            struct Case {
                const char* name;
                double sv_rtol;
                bool null_complement;
            };
            for (const Case problem:
                 {Case{"null complement", 1e-8, true},
                  Case{"resolved complement", 1e-3, false}}) {
                DYNAMIC_SECTION(problem.name)
                {
                    gpr::StableBasisND basis;
                    basis.factorizeKernel(kernel, problem.sv_rtol, 0.0, 0.0);
                    REQUIRE(basis.rank() > 0);
                    REQUIRE(basis.rank() < order);
                    REQUIRE((basis.droppedEigenvalueMax() == 0.0) ==
                            problem.null_complement);

                    const double sigma2 = 1e-5;
                    const double noise = basis.varianceFlooredNoise(sigma2);

                    // Query features beta (one column per query) in the
                    // eigenbasis of the kernel: the cross-covariance is k* = Q
                    // S beta, so the retained coordinates are exactly beta_i, a
                    // discarded direction contributes s_i beta_i (small, but
                    // divided by sigma2 when read as a weight), and the prior
                    // is |beta|^2 plus unrepresented mass. Features beyond the
                    // truncated spectrum are made larger than the retained
                    // ones, as when the design reaches past the basis.
                    constexpr double beyond_retained_scale = 10.0;
                    Eigen::MatrixXd features(order, queries);
                    for (int col = 0; col < queries; ++col)
                        for (int i = 0; i < order; ++i)
                            features(i, col) =
                                normal(rng) * (i < basis.rank()
                                                   ? 1.0
                                                   : beyond_retained_scale);
                    const Eigen::MatrixXd cross =
                        Q * spectrum.cwiseSqrt().asDiagonal() * features;
                    const Eigen::MatrixXd prior_matrix =
                        features.transpose() * features +
                        0.3 * Eigen::MatrixXd::Identity(queries, queries);
                    const Eigen::VectorXd prior = prior_matrix.diagonal();
                    const LongMatrix kernel_long = kernel.cast<long double>();
                    const Eigen::SelfAdjointEigenSolver<LongMatrix> exact(
                        kernel_long);
                    const LongMatrix vectors =
                        exact.eigenvectors().rowwise().reverse();

                    // Reference, in extended precision from the exact
                    // eigenpairs: the posterior of the kernel whose retained
                    // eigenpairs are the basis's and whose discarded directions
                    // carry the signal eigenvalue the basis records for them
                    // (dropped_s2_max). A resolved complement is observed with
                    // that eigenvalue and the cross covariance is read in full.
                    // A null complement has no signal, so a query's component
                    // along it is not read at all.
                    const LongMatrix retained = vectors.leftCols(basis.rank());
                    const LongVector eigenvalues =
                        exact.eigenvalues().reverse().head(basis.rank());
                    const LongMatrix retained_projector =
                        retained * retained.transpose();
                    LongMatrix noisy = retained * eigenvalues.asDiagonal() *
                                       retained.transpose();
                    if (!problem.null_complement)
                        noisy += static_cast<long double>(
                                     basis.droppedEigenvalueMax()) *
                                 (LongMatrix::Identity(order, order) -
                                  retained_projector);
                    noisy.diagonal().array() += static_cast<long double>(noise);
                    const Eigen::LDLT<LongMatrix> factor(noisy);
                    const LongMatrix cross_read =
                        problem.null_complement
                            ? LongMatrix(retained_projector *
                                         cross.cast<long double>())
                            : LongMatrix(cross.cast<long double>());
                    const LongVector alpha_ref =
                        factor.solve(y.cast<long double>());
                    const LongMatrix solved = factor.solve(cross_read);

                    const Eigen::VectorXd alpha = basis.solveNoisy(y, sigma2);
                    const Eigen::VectorXd mean =
                        cross.transpose() * basis.posteriorMeanWeights(alpha);
                    const Eigen::VectorXd variance =
                        basis.posteriorVarianceDiagonal(cross, prior, sigma2);
                    const Eigen::MatrixXd covariance =
                        basis.posteriorCovariance(cross, prior_matrix, sigma2);
                    REQUIRE(mean.size() == queries);
                    REQUIRE(variance.size() == queries);
                    REQUIRE(covariance.rows() == queries);

                    // The eigensolver's backward error is order * eps relative
                    // to the largest eigenvalue (1); the shift `noise`
                    // amplifies it by (1 + noise) / noise in the solve.
                    const long double backward =
                        static_cast<long double>(order) *
                        std::numeric_limits<double>::epsilon() * (1.0 + noise) /
                        noise;
                    long double naive_error = 0.0L;
                    for (int col = 0; col < queries; ++col) {
                        const long double mean_reference =
                            cross_read.col(col).dot(alpha_ref);
                        const long double variance_reference =
                            static_cast<long double>(prior(col)) -
                            cross_read.col(col).dot(solved.col(col));
                        const long double mean_tolerance =
                            backward * cross.col(col).norm() * alpha.norm();
                        const long double variance_tolerance =
                            backward * cross.col(col).squaredNorm();
                        CHECK(std::abs(static_cast<long double>(mean(col)) -
                                       mean_reference) <= mean_tolerance);
                        CHECK(std::abs(static_cast<long double>(variance(col)) -
                                       variance_reference) <=
                              variance_tolerance);
                        CHECK(
                            std::abs(
                                static_cast<long double>(covariance(col, col)) -
                                variance_reference) <= variance_tolerance);
                        CHECK(variance(col) >= 0.0);
                        naive_error =
                            std::max(naive_error,
                                     std::abs(static_cast<long double>(
                                                  cross.col(col).dot(alpha)) -
                                              mean_reference) /
                                         mean_tolerance);
                    }
                    // With a null complement the unprojected k*^T alpha is what
                    // the mean used to be; it misses the shared reference by
                    // many tolerances, which is the inconsistency this test
                    // pins. With a resolved complement alpha already is the
                    // consistent mean.
                    if (problem.null_complement)
                        CHECK(naive_error > 10.0L);
                    else
                        CHECK(naive_error <= 1.0L);
                }
            }
        }

        // Each directed operation over every pair of edge values: zeros of both
        // signs, subnormals, the smallest normal, operands near the underflow
        // guard, DBL_MAX, infinities and NaN. Where the exact value is finite
        // the result is a bound on the right side of it and never crosses zero;
        // it is the correctly directed rounding except below the underflow
        // guard, where it may be one binary64 looser. A finite exact value
        // beyond binary64 is bounded toward zero by DBL_MAX. A NaN operand, 0 *
        // inf and inf - inf give NaN.
        TEST_CASE("Directed binary64 operations bound every edge case",
                  "[hssvd][variance][floor][directed]")
        {
            namespace dir = gpr::extended::directed;
            const double inf = std::numeric_limits<double>::infinity();
            const double guard = dir::kUnderflowGuard;
            const auto& values = directedEdgeValues();
            REQUIRE(values.size() == 37);
            const auto same = [](double x, double y) {
                return (std::isnan(x) && std::isnan(y)) || x == y;
            };
            for (const double a: values) {
                for (const double b: values) {
                    INFO(std::hexfloat << "a = " << a << ", b = " << b);

                    // Sum.
                    {
                        const double s = a + b;
                        double down = s, up = s;
                        if (std::isfinite(a) && std::isfinite(b))
                            exactSum(a, b, down, up);
                        CHECK(same(dir::addDown(a, b), down));
                        CHECK(same(dir::addUp(a, b), up));
                        CHECK(same(dir::subDown(a, -b), down));
                        CHECK(same(dir::subUp(a, -b), up));
                    }

                    // Product.
                    {
                        const ExactReal exact = static_cast<ExactReal>(a) *
                                                static_cast<ExactReal>(b);
                        const double p = a * b;
                        const double down = dir::mulDown(a, b);
                        const double up = dir::mulUp(a, b);
                        double out_down = 0.0, out_up = 0.0;
                        gpr::extended::outwardProduct(a, b, out_down, out_up);
                        CHECK(same(out_down, down));
                        CHECK(same(out_up, up));
                        if (std::isnan(p)) {
                            CHECK(std::isnan(down));
                            CHECK(std::isnan(up));
                        } else if (std::isinf(a) || std::isinf(b)) {
                            CHECK(down == p);
                            CHECK(up == p);
                        } else {
                            const double tight_down = exactDown(exact);
                            const double tight_up = exactUp(exact);
                            const int sign = gpr_test::exactSign(exact);
                            CHECK(gpr_test::exactLessEqual(
                                static_cast<ExactReal>(down), exact));
                            CHECK(gpr_test::exactLessEqual(
                                exact, static_cast<ExactReal>(up)));
                            if (sign > 0) CHECK_FALSE(std::signbit(down));
                            if (sign < 0) CHECK(std::signbit(up));
                            if (sign == 0 || std::fabs(p) >= guard) {
                                CHECK(down == tight_down);
                                CHECK(up == tight_up);
                            } else {
                                CHECK(down >= std::nextafter(tight_down, -inf));
                                CHECK(up <= std::nextafter(tight_up, inf));
                            }
                        }
                    }

                    // Quotient, rounded up. The divisor is nonzero.
                    if (b != 0.0) {
                        const double q = a / b;
                        const double up = dir::divUp(a, b);
                        if (std::isnan(q)) {
                            CHECK(std::isnan(up));
                        } else if (std::isinf(a) || std::isinf(b)) {
                            CHECK(up == q);
                        } else {
                            // up >= a / b exactly, and the binary64 below it is
                            // not: both compared through the exact product with
                            // b.
                            const ExactReal ea = a;
                            const ExactReal eb = b;
                            const auto at_least = [&](double r) {
                                const ExactReal rb =
                                    static_cast<ExactReal>(r) * eb;
                                return b > 0.0
                                           ? gpr_test::exactLessEqual(ea, rb)
                                           : gpr_test::exactLessEqual(rb, ea);
                            };
                            CHECK(at_least(up));
                            if ((a > 0.0) == (b > 0.0) && a != 0.0)
                                CHECK_FALSE(std::signbit(up));
                            if ((a > 0.0) != (b > 0.0) && a != 0.0)
                                CHECK(std::signbit(up));
                            const double below = std::nextafter(up, -inf);
                            if (a == 0.0) {
                                CHECK(up == 0.0);
                            } else if (std::fabs(q) >= guard) {
                                CHECK_FALSE(at_least(below));
                            } else {
                                CHECK_FALSE(
                                    at_least(std::nextafter(below, -inf)));
                            }
                        }
                    }
                }
            }

            // The cases the review reproduced, by value.
            CHECK(dir::divUp(0x1p-1022, 0x1.8p-1022) == 0x1.5555555555556p-1);
            CHECK(dir::mulDown(1e-200, 1e-200) == 0.0);
            CHECK_FALSE(std::signbit(dir::mulDown(1e-200, 1e-200)));
            CHECK(std::signbit(dir::mulUp(-1e-200, 1e-200)));
            const double big = std::numeric_limits<double>::max();
            CHECK(dir::addDown(big, big) == big);
            CHECK(dir::addUp(-big, -big) == -big);
            CHECK(dir::mulDown(big, 2.0) == big);
            CHECK(dir::mulUp(-big, 2.0) == -big);
            CHECK(dir::divUp(-big, 0.5) == -big);
            CHECK(dir::addUp(big, big) == inf);
            CHECK(dir::addDown(-big, -big) == -inf);

            // Fast2Sum requires its first argument to be the larger magnitude.
            // These finite sums used to recover a NaN error through s - a when
            // the smaller operand came first, leaving each result one ulp
            // inside the exact bound.
            const auto check_directed_sum = [&](double a, double b) {
                const ExactReal exact =
                    static_cast<ExactReal>(a) + static_cast<ExactReal>(b);
                const double exact_down = exactDown(exact);
                const double exact_up = exactUp(exact);
                CHECK(dir::addDown(a, b) == exact_down);
                CHECK(dir::addUp(a, b) == exact_up);
                CHECK(dir::subDown(a, -b) == exact_down);
                CHECK(dir::subUp(a, -b) == exact_up);
            };
            const double near = 0x1.0000000000003p+1022;
            check_directed_sum(-near, big);
            check_directed_sum(near, -big);
            check_directed_sum(big, -near);
            check_directed_sum(-big, near);

            // Sweep finite near-overflow cancellations with each operand
            // ordering. Every result is checked against the exact binary128 sum
            // above.
            std::mt19937_64 random(0x56a14d7c9e2b3f01ULL);
            for (int i = 0; i < 256; ++i) {
                const double fraction =
                    static_cast<double>(random() >> 11) * 0x1p-53;
                const double smaller = std::ldexp(1.0 + 0.5 * fraction, 1022);
                check_directed_sum(-smaller, big);
                check_directed_sum(big, -smaller);
                check_directed_sum(smaller, -big);
                check_directed_sum(-big, smaller);
            }

            double down = 0.0, up = 0.0;
            gpr::extended::outwardProduct(
                0.0, std::numeric_limits<double>::quiet_NaN(), down, up);
            CHECK(std::isnan(down));
            CHECK(std::isnan(up));
            gpr::extended::outwardProduct(0.0, inf, down, up);
            CHECK(std::isnan(down));
            CHECK(std::isnan(up));
        }

        namespace {

        ExactReal exactPow2(int exponent)
        {
            ExactReal out = 1;
            while (exponent > 1000) {
                out *= static_cast<ExactReal>(std::ldexp(1.0, 1000));
                exponent -= 1000;
            }
            while (exponent < -1000) {
                out *= static_cast<ExactReal>(std::ldexp(1.0, -1000));
                exponent += 1000;
            }
            return out * static_cast<ExactReal>(std::ldexp(1.0, exponent));
        }

        ExactReal toExact(long double value)
        {
            return static_cast<ExactReal>(value);
        }

        ExactReal toExact(const gpr::extended::DoubleDouble& value)
        {
            return static_cast<ExactReal>(value.hi) +
                   static_cast<ExactReal>(value.lo);
        }

        template <typename Work>
        Work workPow2(int exponent)
        {
            if constexpr (std::is_same_v<Work, gpr::extended::DoubleDouble>)
                return Work(std::ldexp(1.0, exponent));
            else
                return std::ldexp(static_cast<long double>(1), exponent);
        }

        }  // namespace

        // The bordered factor B_ij = d_i v_ij sqrt(lambda_j) with entries that
        // land below the normal range of the working type, and squares that do.
        // Every input carries at most 26 significand bits and every root is a
        // power of two, so the exact B* is exact in binary128 and the departure
        //   G = Bh Bh^T - B* B*^T = E B*^T + B* E^T + E E^T,  E = Bh - B*,
        // follows from what the working type formed. The relative gamma_3 model
        // alone gave bb ||Bh||_F^2, which is 0 here: the squares underflow, and
        // an entry of the second column is off by up to a subnormal step
        // absolutely.
        TEMPLATE_TEST_CASE("Formed factor bound covers entries that underflow",
                           "[hssvd][variance][enclosure]", long double,
                           gpr::extended::DoubleDouble)
        {
            using Work = TestType;
            using Matrix = Eigen::Matrix<Work, Eigen::Dynamic, Eigen::Dynamic>;
            using Vector = Eigen::Matrix<Work, Eigen::Dynamic, 1>;
            const int half = std::numeric_limits<Work>::min_exponent / 2;
            const Eigen::Index n = 3;
            const Eigen::Index rank = 2;

            const long d_mantissa[3] = {0x2000003, 0x2AAAAAB, 0x3000001};
            const long v_mantissa[3][3] = {{0x2345677, 0x3456789, 0x2ABCDEF},
                                           {0x3FEDCBB, 0x2468ACF, 0x3579BDF},
                                           {0x2FEDCB9, 0x2123457, 0x3ABCDE1}};
            Vector d(n);
            Matrix v(n, n);
            for (Eigen::Index i = 0; i < n; ++i) {
                d(i) = Work(static_cast<double>(d_mantissa[i])) *
                       workPow2<Work>(half - 28 - 25);
                for (Eigen::Index k = 0; k < n; ++k)
                    v(i, k) = Work(
                        std::ldexp(static_cast<double>(v_mantissa[i][k]), -26));
            }
            // Ascending; the factor takes the two largest. The first column is
            // normal with squares below the normal range, the second lands
            // below it.
            Vector lambda(n);
            lambda(0) = Work(0);
            lambda(1) = workPow2<Work>(2 * half);
            lambda(2) = Work(std::ldexp(1.0, -6));
            const int root_exponent[2] = {-3, half};

            const gpr::extended::FormedFactor<Work> formed =
                gpr::extended::formScaledFactor<Work>(d, v, lambda, rank, 3);
            REQUIRE(formed.B.rows() == n);
            REQUIRE(formed.B.cols() == rank);
            CHECK(formed.underflow);

            // Everything below at 2^shift, so the products of the departure
            // stay in the binary128 range for the x87 type as well.
            const int shift = -2 * half;
            ExactReal exact_b[3][2] = {};
            ExactReal error[3][2] = {};
            bool rounded = false;
            for (Eigen::Index j = 0; j < rank; ++j) {
                const Eigen::Index src = n - 1 - j;
                for (Eigen::Index i = 0; i < n; ++i) {
                    const ExactReal b = toExact(d(i)) * toExact(v(i, src)) *
                                        exactPow2(root_exponent[j]);
                    const ExactReal formed_b = toExact(formed.B(i, j));
                    exact_b[i][j] = b * exactPow2(shift);
                    error[i][j] = (formed_b - b) * exactPow2(shift);
                    if (gpr_test::exactSign(error[i][j]) != 0) rounded = true;
                }
            }
            REQUIRE(rounded);
            ExactReal largest = 0;
            for (Eigen::Index i = 0; i < n; ++i) {
                for (Eigen::Index k = 0; k < n; ++k) {
                    ExactReal g = 0;
                    for (Eigen::Index j = 0; j < rank; ++j)
                        g += error[i][j] * exact_b[k][j] +
                             exact_b[i][j] * error[k][j] +
                             error[i][j] * error[k][j];
                    g = gpr_test::exactAbs(g);
                    if (gpr_test::exactLess(largest, g)) largest = g;
                }
            }
            REQUIRE(gpr_test::exactSign(largest) > 0);
            // ||G||_F <= 3 max |G_ik| for a 3 by 3 G; 4 leaves room for the
            // binary128 rounding of the sums above.
            const ExactReal bound = toExact(formed.gram_error) *
                                    exactPow2(shift) * exactPow2(shift);
            INFO("gram error bound 2^-2shift x "
                 << static_cast<double>(bound)
                 << ", largest departure 2^-2shift x "
                 << static_cast<double>(largest));
            CHECK(gpr_test::exactLessEqual(ExactReal(4) * largest, bound));

            // The norm the QR term multiplies is an upper bound too, at
            // 2^-half.
            ExactReal norm2 = 0;
            for (Eigen::Index j = 0; j < rank; ++j)
                for (Eigen::Index i = 0; i < n; ++i) {
                    const ExactReal b =
                        exact_b[i][j] * exactPow2(-shift - half);
                    norm2 += b * b;
                }
            const ExactReal norm = toExact(formed.norm) * exactPow2(-half);
            CHECK(gpr_test::exactLessEqual(norm2, norm * norm));
        }
#endif

        // A working value without a bound fails explicitly. Comparing a NaN is
        // false both ways, so rounding it used to return its high limb as if it
        // bounded the value. A double-double overflow leaves hi = inf and lo =
        // NaN.
        TEST_CASE("Rounding a non-number to binary64 fails explicitly",
                  "[hssvd][variance][enclosure]")
        {
            using gpr::extended::DoubleDouble;
            using gpr::extended::roundDownToDouble;
            using gpr::extended::roundUpToDouble;
            const double inf = std::numeric_limits<double>::infinity();
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const double big = 1e308;

            const DoubleDouble overflow =
                DoubleDouble(big) * DoubleDouble(10.0);
            REQUIRE(std::isnan(overflow.lo));
            CHECK_THROWS_AS(roundUpToDouble<DoubleDouble>(overflow),
                            std::range_error);
            CHECK_THROWS_AS(roundDownToDouble<DoubleDouble>(overflow),
                            std::range_error);
            CHECK_THROWS_AS(
                roundUpToDouble<DoubleDouble>(DoubleDouble(1.0, nan)),
                std::range_error);
            CHECK_THROWS_AS(roundDownToDouble<DoubleDouble>(DoubleDouble(nan)),
                            std::range_error);
            CHECK_THROWS_AS(roundUpToDouble<long double>(
                                std::numeric_limits<long double>::quiet_NaN()),
                            std::range_error);
            CHECK_THROWS_AS(roundDownToDouble<long double>(
                                std::numeric_limits<long double>::quiet_NaN()),
                            std::range_error);

            // The comparisons of a double-double with a NaN limb are false, and
            // equality is false too.
            const DoubleDouble bad(1.0, nan);
            CHECK_FALSE(bad < DoubleDouble(2.0));
            CHECK_FALSE(DoubleDouble(0.0) < bad);
            CHECK_FALSE(bad == bad);
            CHECK_FALSE(gpr::extended::isfinite(overflow));

            // A clean infinity is a bound: +inf above anything, -inf below.
            CHECK(roundUpToDouble<DoubleDouble>(DoubleDouble(inf)) == inf);
            CHECK(roundDownToDouble<DoubleDouble>(DoubleDouble(-inf)) == -inf);
            // A long double beyond binary64 rounds up to +inf and down to
            // DBL_MAX. Where long double has the exponent range of double its
            // largest value is DBL_MAX itself.
            if constexpr (std::numeric_limits<long double>::max_exponent >
                          std::numeric_limits<double>::max_exponent) {
                CHECK(roundUpToDouble<long double>(
                          std::numeric_limits<long double>::max()) == inf);
            } else {
                CHECK(roundUpToDouble<long double>(
                          std::numeric_limits<long double>::max()) ==
                      std::numeric_limits<double>::max());
            }
            CHECK(roundDownToDouble<long double>(
                      std::numeric_limits<long double>::max()) ==
                  std::numeric_limits<double>::max());
        }

        // A double-double compares like the binary64 it extends. <= and >= used
        // to be the negations of > and <, so a NaN compared true and -inf >= 0
        // held, and < and > were false for every infinity. The interval gate
        // decides its sign and order from these comparisons.
        TEST_CASE("Double-double comparisons follow IEEE binary64",
                  "[hssvd][variance][enclosure][extended]")
        {
            using gpr::extended::DoubleDouble;
            const double inf = std::numeric_limits<double>::infinity();
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const double big = std::numeric_limits<double>::max();
            const double tiny = std::numeric_limits<double>::denorm_min();
            const double values[] = {nan, -inf, -big, -1.0, -tiny, -0.0,
                                     0.0, tiny, 1.0,  big,  inf};
            for (const double x: values) {
                for (const double y: values) {
                    INFO("x = " << x << ", y = " << y);
                    const DoubleDouble a(x), b(y);
                    CHECK((a < b) == (x < y));
                    CHECK((a > b) == (x > y));
                    CHECK((a <= b) == (x <= y));
                    CHECK((a >= b) == (x >= y));
                    CHECK((a == b) == (x == y));
                    CHECK((a != b) == (x != y));
                }
            }

            // A NaN in either limb, or an infinite low limb, is not a number:
            // every ordered comparison and == are false against anything, != is
            // true.
            const DoubleDouble overflow =
                DoubleDouble(1e308) * DoubleDouble(10.0);
            REQUIRE(std::isnan(overflow.lo));
            for (const DoubleDouble& bad:
                 {DoubleDouble(1.0, nan), DoubleDouble(nan, 0.0),
                  DoubleDouble(-inf, nan), DoubleDouble(1.0, inf), overflow}) {
                for (const double y: {-inf, -1.0, 0.0, 1.0, inf}) {
                    INFO("bad = (" << bad.hi << ", " << bad.lo
                                   << "), y = " << y);
                    const DoubleDouble b(y);
                    CHECK_FALSE(bad < b);
                    CHECK_FALSE(bad > b);
                    CHECK_FALSE(bad <= b);
                    CHECK_FALSE(bad >= b);
                    CHECK_FALSE(bad == b);
                    CHECK(bad != b);
                    CHECK_FALSE(b < bad);
                    CHECK_FALSE(b > bad);
                    CHECK_FALSE(b <= bad);
                    CHECK_FALSE(b >= bad);
                }
            }

            // The low limb orders values with the same high limb.
            const DoubleDouble one(1.0);
            const DoubleDouble above(1.0, std::ldexp(1.0, -60));
            const DoubleDouble below(1.0, -std::ldexp(1.0, -60));
            CHECK(below < one);
            CHECK(one < above);
            CHECK(below <= one);
            CHECK_FALSE(above <= one);
            CHECK(above >= one);
            CHECK_FALSE(below >= one);
            CHECK(DoubleDouble(-0.0) == DoubleDouble(0.0));
            CHECK(DoubleDouble(-0.0) <= DoubleDouble(0.0));
            CHECK(DoubleDouble(0.0) >= DoubleDouble(-0.0));
        }

        // value * scale beyond binary64 is bounded, not NaN: the upper end goes
        // to +inf, the lower end to the largest finite value, and negative
        // values mirror that. A double-double product that overflows has NaN
        // limbs, which these used to return. Tested for both working types.
        TEMPLATE_TEST_CASE("Scaled bounds stay bounds on binary64 overflow",
                           "[hssvd][variance][enclosure]", long double,
                           gpr::extended::DoubleDouble)
        {
            using Work = TestType;
            const double inf = std::numeric_limits<double>::infinity();
            const double big = 1e308;
            const auto scale =
                gpr::extended::varianceScaleEnclosure<Work>(2.0, 1.0);
            REQUIRE(scale.valid);

            CHECK(gpr::extended::scaledUpperBound(big, scale) == inf);
            CHECK(gpr::extended::scaledLowerBound(big, scale) ==
                  std::numeric_limits<double>::max());
            CHECK(gpr::extended::scaledLowerBound(-big, scale) == -inf);
            CHECK(gpr::extended::scaledUpperBound(-big, scale) ==
                  std::numeric_limits<double>::lowest());
            CHECK_FALSE(
                std::isnan(gpr::extended::scaledUpperBound(big, scale)));
            CHECK_FALSE(
                std::isnan(gpr::extended::scaledLowerBound(big, scale)));

            // Below the overflow the bounds still bracket: 1.5 * (4 +- a step).
            const double lower = gpr::extended::scaledLowerBound(1.5, scale);
            const double upper = gpr::extended::scaledUpperBound(1.5, scale);
            CHECK(lower < 6.0);
            CHECK(upper > 6.0);
            CHECK(upper - lower < 1e-13);
            CHECK(gpr::extended::scaledLowerBound(0.0, scale) == 0.0);
            CHECK(gpr::extended::scaledUpperBound(0.0, scale) == 0.0);
            CHECK(gpr::extended::scaledUpperBound(inf, scale) == inf);
            CHECK_THROWS_AS(
                gpr::extended::scaledUpperBound(
                    std::numeric_limits<double>::quiet_NaN(), scale),
                std::range_error);
            CHECK_THROWS_AS(
                gpr::extended::scaledLowerBound(
                    std::numeric_limits<double>::quiet_NaN(), scale),
                std::range_error);
        }

        // value * scale below the working range is bounded on the side of its
        // sign. 1e-150 * (1e-100)^2 underflows the double-double product to 0,
        // whose outward step is -DBL_MIN: the lower bound of a positive value
        // used to be negative, and the upper bound of a negative value
        // positive. The bound away from zero still steps outward.
        TEMPLATE_TEST_CASE("Scaled bounds keep their sign on underflow",
                           "[hssvd][variance][enclosure]", long double,
                           gpr::extended::DoubleDouble)
        {
            using Work = TestType;
            const auto scale =
                gpr::extended::varianceScaleEnclosure<Work>(1e-100, 1.0);
            REQUIRE(scale.valid);
            for (const double value: {1e-150, 1e-300, 5e-324, 1e-10, 1.0}) {
                INFO("value = " << value);
                const double lower =
                    gpr::extended::scaledLowerBound(value, scale);
                const double upper =
                    gpr::extended::scaledUpperBound(value, scale);
                CHECK(lower >= 0.0);
                CHECK_FALSE(std::signbit(lower));
                CHECK(upper > 0.0);
                CHECK(upper >= lower);
                const double negative_lower =
                    gpr::extended::scaledLowerBound(-value, scale);
                const double negative_upper =
                    gpr::extended::scaledUpperBound(-value, scale);
                CHECK(negative_upper <= 0.0);
                CHECK(std::signbit(negative_upper));
                CHECK(negative_lower < 0.0);
                CHECK(negative_upper >= negative_lower);
                CHECK(negative_lower == -upper);
                CHECK(negative_upper == -lower);
            }
        }

        // The noise report scales by the outward enclosure of y_scale^2 and the
        // calibration, never by the binary64 product y_scale * y_scale, which
        // can lie above the exact square and then make `floored` exceed the
        // exact product.
        TEST_CASE(
            "Noise report scale is an outward enclosure of y_scale squared",
            "[hssvd][variance][enclosure]")
        {
            using gpr::extended::DoubleDouble;
            const double eta = std::ldexp(1.0, -20);
            gpr::StableBasisND basis;
            basis.factorizeKernel(rankOneAsymmetricKernel(eta), 0.0, 0.0);

            // A y whose binary64 square rounds up: the fma error of y * y is
            // negative.
            double y = 0.0;
            double square = 0.0;
            double square_error = 0.0;
            for (int k = 1; k < 4096; ++k) {
                y = 1.0 + k * 0.000123456789;
                square = y * y;
                square_error = std::fma(y, y, -square);
                if (square_error < 0.0) break;
            }
            REQUIRE(square_error < 0.0);

            // A noise that is a power of two keeps the products below exact,
            // and sits above the condition floor so the floor does not move it.
            const double sigma2 = std::ldexp(1.0, -10);
            const auto unit = basis.borderedNoiseReport(sigma2);
            REQUIRE(unit.floored == sigma2);
            REQUIRE(unit.certified);

            // The exact product sigma2 * y^2 = sigma2 * square + sigma2 *
            // error, held exactly as a double-double.
            const DoubleDouble exact(sigma2 * square, sigma2 * square_error);
            const double exact_down = gpr::extended::roundDownToDouble(exact);
            REQUIRE(exact_down < sigma2 * square);

            const auto enclosed = basis.borderedNoiseReport(sigma2, y, 1.0);
            CHECK(enclosed.floored <= exact_down);
            CHECK(enclosed.requested <= exact_down);
            CHECK(enclosed.interval == enclosed.floored);
            // The scalar overload takes its scale as given: with the rounded-up
            // square it reports a floored noise above the exact product, which
            // is not a lower bound. That is why the report no longer goes
            // through it.
            const auto scalar = basis.borderedNoiseReport(sigma2, square);
            CHECK(scalar.floored > exact_down);

            // The calibration factor is part of the scale: doubling it doubles
            // every endpoint exactly.
            const auto doubled = basis.borderedNoiseReport(sigma2, y, 2.0);
            CHECK(doubled.floored == 2.0 * enclosed.floored);
            CHECK(doubled.requested == 2.0 * enclosed.requested);
            CHECK(doubled.certificate_gap == 2.0 * enclosed.certificate_gap);
            const auto halved = basis.borderedNoiseReport(sigma2, y, 0.5);
            CHECK(halved.floored == 0.5 * enclosed.floored);

            // The decision is the strict comparison of the reported endpoints.
            CHECK(enclosed.certified ==
                  (enclosed.floored > enclosed.certificate_gap));
            // An invalid scale or calibration is an error, not a fallback.
            CHECK_THROWS_AS(basis.borderedNoiseReport(sigma2, y, 0.0),
                            std::runtime_error);
            CHECK_THROWS_AS(basis.borderedNoiseReport(sigma2, 0.0, 1.0),
                            std::runtime_error);
            CHECK_THROWS_AS(
                basis.borderedNoiseReport(
                    sigma2, std::numeric_limits<double>::infinity(), 1.0),
                std::runtime_error);
        }

        // A skipped entry has been replaced by another certified formula, so
        // the floor neither rewrites nor counts it.
        TEST_CASE("Schur floor leaves skipped entries untouched and uncounted",
                  "[hssvd][variance][floor]")
        {
            using gpr::StableBasisND;
            const double inf = std::numeric_limits<double>::infinity();
            StableBasisND basis;
            basis.factorizeKernel(Eigen::MatrixXd::Ones(1, 1), 0.0, 0.0);
            REQUIRE(basis.supportsBorderedVarianceInterval());
            const Eigen::MatrixXd cross = Eigen::MatrixXd::Ones(1, 3);
            Eigen::VectorXd prior(3);
            prior << 0.5, 0.25, 2.0;
            Eigen::VectorXd value(3);
            value << -std::ldexp(1.0, -60), -0.25, -0.5;

            // Skipping the first entry leaves it as computed and drops it from
            // the counts; the other two are as without the skip.
            StableBasisND::resetSchurFloorTotals();
            const std::vector<char> skip = {1, 0, 0};
            Eigen::VectorXd partial = value;
            const auto report = basis.floorCertifiedSchurDiagonal(
                cross, prior, 1.0, partial, &skip);
            CHECK(report.floored == 0);
            CHECK(report.proven_negative == 1);
            CHECK(report.raised == 1);
            CHECK(report.uncertified == 0);
            CHECK(partial(0) == value(0));
            CHECK(partial(1) == inf);
            CHECK(partial(2) > 0.0);
            CHECK(partial(2) <= 1.5);
            const auto totals = StableBasisND::schurFloorTotals();
            CHECK(totals.floored == 0);
            CHECK(totals.proven_negative == 1);
            CHECK(totals.raised == 1);

            // Skipping everything touches and counts nothing.
            StableBasisND::resetSchurFloorTotals();
            const std::vector<char> all = {1, 1, 1};
            Eigen::VectorXd untouched = value;
            const auto none = basis.floorCertifiedSchurDiagonal(
                cross, prior, 1.0, untouched, &all);
            CHECK(none.floored + none.proven_negative + none.raised +
                      none.uncertified ==
                  0);
            CHECK(untouched == value);
            const auto zero_totals = StableBasisND::schurFloorTotals();
            CHECK(zero_totals.floored + zero_totals.proven_negative +
                      zero_totals.raised + zero_totals.uncertified ==
                  0);

            const std::vector<char> wrong = {0, 1};
            Eigen::VectorXd bad = value;
            CHECK_THROWS_AS(basis.floorCertifiedSchurDiagonal(cross, prior, 1.0,
                                                              bad, &wrong),
                            std::invalid_argument);
        }

        // k*(x*) = A_train a* feeds a solve that is only stationary in the
        // exact right-hand side: a perturbation dk raises the variance by up to
        // |dk|^2 / sigma2. For a query in the range of the training design the
        // variance itself is near sigma2, so at the condition floor the
        // binary64 rounding of k* moves it by a fraction far above the final
        // rounding, in either working type. The design variance forms k* in the
        // working type and is pinned against an independent evaluation in the
        // working type, and the same evaluation with k* rounded to binary64
        // first returns a different binary64 variance for some of those
        // queries: an implementation that rounds k* fails the pin.
        TEST_CASE(
            "Design variance forms the cross covariance in the working type",
            "[hssvd][variance][enclosure]")
        {
            using Work = gpr::extended::WorkingReal;
            using WMatrix = Eigen::Matrix<Work, Eigen::Dynamic, Eigen::Dynamic>;
            using WVector = Eigen::Matrix<Work, Eigen::Dynamic, 1>;
            Eigen::MatrixXd X(10, 2);
            for (int i = 0; i < 10; ++i) {
                X(i, 0) = -1.0 + 0.22 * i;
                X(i, 1) = 0.5 * std::cos(0.4 * i);
            }
            gpr::StableBasisND basis;
            basis.factorize(X, Eigen::VectorXd::Constant(2, 0.8), 1.0, 4, false,
                            0.2);
            const Eigen::MatrixXd& design = basis.trainingDesignForTesting();
            REQUIRE(design.size() > 0);
            const Eigen::Index N = design.cols();

            std::mt19937 rng(20260620);
            std::normal_distribution<double> normal(0.0, 1.0);
            // Six general queries, then six in the range of the training
            // design.
            Eigen::MatrixXd A_E(12, N);
            for (Eigen::Index i = 0; i < 6; ++i)
                for (Eigen::Index j = 0; j < N; ++j)
                    A_E(i, j) = normal(rng) * std::ldexp(1.0, -(int)(j % 3));
            for (Eigen::Index i = 6; i < A_E.rows(); ++i) {
                Eigen::VectorXd c(design.rows());
                for (Eigen::Index k = 0; k < c.size(); ++k)
                    c(k) = normal(rng);
                A_E.row(i) = (design.transpose() * c).transpose();
            }

            const double sigma2 = 1e-14;
            const double floored = basis.conditionFlooredNoise(sigma2);
            const Work sigma2_ext(floored);
            using std::sqrt;
            const WMatrix A_ext = design.cast<Work>();
            const Eigen::Index nobs = A_ext.rows();
            WMatrix stacked(N + nobs, nobs);
            stacked.topRows(N) = A_ext.transpose();
            stacked.bottomRows(nobs) =
                sqrt(sigma2_ext) * WMatrix::Identity(nobs, nobs);
            Eigen::HouseholderQR<WMatrix> qr(stacked);
            const WMatrix R_m = qr.matrixQR()
                                    .topLeftCorner(nobs, nobs)
                                    .template triangularView<Eigen::Upper>();
            const Eigen::MatrixXd Kstar_double = A_E * design.transpose();

            const auto evaluate = [&](bool double_cross,
                                      std::vector<Work>& unrounded) {
                Eigen::VectorXd out(A_E.rows());
                unrounded.assign(static_cast<std::size_t>(A_E.rows()), Work(0));
                for (Eigen::Index i = 0; i < A_E.rows(); ++i) {
                    const WVector a = A_E.row(i).transpose().cast<Work>();
                    WVector ks =
                        double_cross
                            ? WVector(
                                  Kstar_double.row(i).transpose().cast<Work>())
                            : WVector(A_ext * a);
                    R_m.transpose()
                        .template triangularView<Eigen::Lower>()
                        .solveInPlace(ks);
                    R_m.template triangularView<Eigen::Upper>().solveInPlace(
                        ks);
                    const WVector residual = a - A_ext.transpose() * ks;
                    const Work value =
                        residual.squaredNorm() + sigma2_ext * ks.squaredNorm();
                    unrounded[static_cast<std::size_t>(i)] = value;
                    out(i) = gpr::extended::roundUpToDouble(value);
                }
                return out;
            };
            std::vector<Work> expected_work;
            std::vector<Work> rounded_work;
            const Eigen::VectorXd expected = evaluate(false, expected_work);
            const Eigen::VectorXd rounded = evaluate(true, rounded_work);
            const Eigen::VectorXd actual =
                basis.rangeVarianceFromDesignForTesting(A_E, sigma2);
            int differing = 0;
            int observable = 0;
            for (Eigen::Index i = 0; i < expected.size(); ++i) {
                INFO("row " << i << std::setprecision(17) << " expected "
                            << expected(i) << " with binary64 k* "
                            << rounded(i));
                CHECK(actual(i) == expected(i));
                if (rounded_work[static_cast<std::size_t>(i)] !=
                    expected_work[static_cast<std::size_t>(i)])
                    ++differing;
                if (rounded(i) != expected(i)) ++observable;
            }
            // The working-type values differ where k* is rounded to binary64
            // first, and for the queries in the range of the design so do the
            // binary64 variances the basis returns.
            CHECK(differing >= 1);
            CHECK(observable >= 1);
        }

        // A retained basis that has lost orthogonality: Psi = Q T with Q
        // orthonormal and T = I + 2e-4 W, so Psi^T Psi = I + O(1e-4). One
        // projection Psi^T k then misses the coefficient of k in span(Psi) by
        // O(1e-4), and the unresolved tail is a small difference of large
        // terms, so the variance misses by 7 to 20 percent. The second pass of
        // the reorthogonalized projection leaves a coefficient error of
        // O(1e-8), a variance error near 1e-4. The reference is a
        // high-precision QR of Psi, which projects exactly and shares no
        // formula with either pass.
        TEST_CASE(
            "Stable range variance reorthogonalizes a basis that lost "
            "orthogonality",
            "[hssvd][variance][reorthogonalization][mpmath]")
        {
            const StablePosteriorVarianceScope stable_variance;
            constexpr Eigen::Index observations = 8;
            constexpr Eigen::Index rank = 4;
            constexpr Eigen::Index queries = 3;
            constexpr double orthogonality_loss = 2.0e-4;
            constexpr double tail_fraction = 1.0e-2;
            constexpr double sigma2 = 1.0e-6;

            Eigen::MatrixXd raw(observations, rank);
            for (Eigen::Index row = 0; row < observations; ++row)
                for (Eigen::Index col = 0; col < rank; ++col)
                    raw(row, col) =
                        std::sin(1.3 * static_cast<double>(row + 1) *
                                     static_cast<double>(col + 1) +
                                 0.4 * static_cast<double>(row));
            const Eigen::MatrixXd orthonormal =
                Eigen::HouseholderQR<Eigen::MatrixXd>(raw).householderQ() *
                Eigen::MatrixXd::Identity(observations, rank);
            Eigen::MatrixXd mixing = Eigen::MatrixXd::Identity(rank, rank);
            for (Eigen::Index row = 0; row < rank; ++row)
                for (Eigen::Index col = 0; col < rank; ++col)
                    mixing(row, col) +=
                        orthogonality_loss *
                        std::sin(2.1 * static_cast<double>(row) -
                                 1.7 * static_cast<double>(col) + 0.3);
            const Eigen::MatrixXd psi = orthonormal * mixing;
            Eigen::VectorXd singular(rank);
            singular << 2.0, 1.0, 0.5, 0.25;
            const double loss =
                (psi.transpose() * psi - Eigen::MatrixXd::Identity(rank, rank))
                    .cwiseAbs()
                    .maxCoeff();
            REQUIRE(loss > 1.0e-4);
            REQUIRE(loss < 1.0e-3);

            // Each query has a component in the range and one outside it, so
            // the projection is a genuine reduction rather than an identity.
            Eigen::MatrixXd cross(observations, queries);
            for (Eigen::Index col = 0; col < queries; ++col) {
                Eigen::VectorXd range_part(rank);
                for (Eigen::Index mode = 0; mode < rank; ++mode)
                    range_part(mode) = std::cos(
                        0.9 * static_cast<double>((col + 1) * (mode + 2)));
                for (Eigen::Index row = 0; row < observations; ++row)
                    cross(row, col) =
                        orthonormal.row(row).dot(range_part) +
                        0.5 * std::sin(1.1 * static_cast<double>((col + 2) *
                                                                 (row + 1)));
            }

            gpr::StableBasisND basis;
            basis.setRetainedSpectrumForTesting(psi, singular);
            const double floored = basis.varianceFlooredNoise(sigma2);

            // The prior leaves a one percent unresolved tail over the exact
            // coordinates.
            const Eigen::MatrixXd exact_coefficients =
                (psi.transpose() * psi).ldlt().solve(psi.transpose() * cross);
            Eigen::VectorXd prior(queries);
            Eigen::VectorXd signal(queries);
            for (Eigen::Index col = 0; col < queries; ++col) {
                prior(col) =
                    (1.0 + tail_fraction) * exact_coefficients.col(col)
                                                .cwiseQuotient(singular)
                                                .squaredNorm();
                signal(col) = prior(col);
            }

            const Eigen::VectorXd reference = mpmathQrRangePosteriorVariance(
                psi, singular, floored, cross, prior);
            const Eigen::VectorXd one_pass = mpmathRangePosteriorVariance(
                psi, singular, floored, cross, prior);
            const Eigen::VectorXd actual = basis.stableRangePosteriorDiagonal(
                cross, prior, signal, sigma2);

            constexpr double accepted_relative_error = 1.0e-3;
            constexpr double one_pass_relative_error = 5.0e-3;
            for (Eigen::Index col = 0; col < queries; ++col) {
                REQUIRE(reference(col) > 0.0);
                const double one_pass_error =
                    std::abs(one_pass(col) - reference(col)) / reference(col);
                const double actual_error =
                    std::abs(actual(col) - reference(col)) / reference(col);
                std::printf(
                    "[reorthogonalization] query=%lld one-pass=%.3e "
                    "actual=%.3e\n",
                    static_cast<long long>(col), one_pass_error, actual_error);
                CHECK(one_pass_error > one_pass_relative_error);
                CHECK(actual_error <= accepted_relative_error);
            }
        }
