// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Posterior-mean derivative primitives of the C API (Section 6c) on three
// trained models: Muller-Brown and a symmetric Eckart barrier written in
// the three interatomic distances of a triatomic (9 coordinates; the model
// kernel sees distances only), and the six-atom H + CH4 bead geometries of
// bench/instanton_gp/data with a Lennard-Jones oracle (18 coordinates).

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "DenseJointReference.h"
#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/capi/gpridge_c.h"
#include "gpr/covariance_functions/KernelOperator.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/ml/PosteriorDerivatives.h"

namespace {

using RowMatrix =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct Data {
    int n_coords = 0;
    std::vector<double> R, E, G;
    int rows() const
    {
        return static_cast<int>(E.size());
    }
    void add(const std::vector<double>& x, double e,
             const std::vector<double>& g)
    {
        R.insert(R.end(), x.begin(), x.end());
        E.push_back(e);
        G.insert(G.end(), g.begin(), g.end());
    }
};

using Oracle = void (*)(const std::vector<double>&, double&,
                        std::vector<double>&);

/// Internal coordinates (r01 - 2, r02 - 1, r12 - 2.5) of a triatomic.
constexpr double kMbOffset[3] = {2.0, 1.0, 2.5};
/// Internal coordinates (r01 - 2, r02 - 2, r12 - 2): zero is equilateral.
constexpr double kEckartOffset[3] = {2.0, 2.0, 2.0};

using InternalSurface = void (*)(const double* q, double& e, double* g);

void mullerBrownInternal(const double* q, double& e, double* g)
{
    double g2[2];
    EXPECT_EQ(gpr_potential_muller_brown(q, &e, g2), GPR_SUCCESS);
    e += 50.0 * q[2] * q[2];
    g[0] = g2[0];
    g[1] = g2[1];
    g[2] = 100.0 * q[2];
}

// V0 sech^2(x/a) + k/2 (y^2 + z^2): a symmetric Eckart barrier at x = 0.
void eckartInternal(const double* q, double& e, double* g)
{
    constexpr double V0 = 1.0, a = 0.3, k = 4.0;
    const double s = 1.0 / std::cosh(q[0] / a);
    e = V0 * s * s + 0.5 * k * (q[1] * q[1] + q[2] * q[2]);
    g[0] = -2.0 * V0 * s * s * std::tanh(q[0] / a) / a;
    g[1] = k * q[1];
    g[2] = k * q[2];
}

constexpr int kPairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};

void onTriatomic(InternalSurface surface, const double* offset,
                 const std::vector<double>& x, double& e,
                 std::vector<double>& g)
{
    double q[3], r[3];
    Eigen::Vector3d u[3];
    for (int p = 0; p < 3; ++p) {
        const Eigen::Vector3d d =
            Eigen::Map<const Eigen::Vector3d>(x.data() + 3 * kPairs[p][1]) -
            Eigen::Map<const Eigen::Vector3d>(x.data() + 3 * kPairs[p][0]);
        r[p] = d.norm();
        u[p] = d / r[p];
        q[p] = r[p] - offset[p];
    }
    double gq[3];
    surface(q, e, gq);
    g.assign(9, 0.0);
    for (int p = 0; p < 3; ++p)
        for (int c = 0; c < 3; ++c) {
            g[3 * kPairs[p][1] + c] += gq[p] * u[p](c);
            g[3 * kPairs[p][0] + c] -= gq[p] * u[p](c);
        }
}

void mullerBrown9(const std::vector<double>& x, double& e,
                  std::vector<double>& g)
{
    onTriatomic(mullerBrownInternal, kMbOffset, x, e, g);
}

void eckart9(const std::vector<double>& x, double& e, std::vector<double>& g)
{
    onTriatomic(eckartInternal, kEckartOffset, x, e, g);
}

/// A planar triatomic with the given internal coordinates, turned by a
/// fixed rotation so no Cartesian axis is special.
std::vector<double> triatomic(const double* offset, double q0, double q1,
                              double q2)
{
    const double r01 = q0 + offset[0], r02 = q1 + offset[1],
                 r12 = q2 + offset[2];
    const double c = (r01 * r01 + r02 * r02 - r12 * r12) / (2.0 * r01 * r02);
    const Eigen::Vector3d atoms[3] = {
        Eigen::Vector3d(0.1, -0.2, 0.3), Eigen::Vector3d(0.1 + r01, -0.2, 0.3),
        Eigen::Vector3d(0.1 + r02 * c, -0.2 + r02 * std::sqrt(1.0 - c * c),
                        0.3)};
    const Eigen::Matrix3d turn =
        (Eigen::AngleAxisd(0.4, Eigen::Vector3d(1.0, 2.0, 2.0).normalized()))
            .toRotationMatrix();
    std::vector<double> x(9);
    for (int a = 0; a < 3; ++a)
        Eigen::Map<Eigen::Vector3d>(x.data() + 3 * a) = turn * atoms[a];
    return x;
}

std::vector<double> flatten(const std::vector<std::vector<double>>& points)
{
    std::vector<double> out;
    for (const auto& x: points)
        out.insert(out.end(), x.begin(), x.end());
    return out;
}

void lj6(const std::vector<double>& x, double& e, std::vector<double>& g)
{
    g.assign(18, 0.0);
    ASSERT_EQ(gpr_potential_lj(x.data(), 6, 0.05, 1.8, &e, g.data()),
              GPR_SUCCESS);
}

Data sample(Oracle oracle, const std::vector<std::vector<double>>& points)
{
    Data data;
    data.n_coords = static_cast<int>(points.front().size());
    for (const auto& x: points) {
        double e = 0.0;
        std::vector<double> g;
        oracle(x, e, g);
        data.add(x, e, g);
    }
    return data;
}

std::vector<std::vector<double>> beadRows()
{
    const char* root = std::getenv("GPR_TEST_SOURCE_ROOT");
    std::string path = root ? std::string(root) : std::string(".");
    path += "/bench/instanton_gp/data/cbe150_n160.txt";
    std::ifstream in(path);
    std::vector<std::vector<double>> rows;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::vector<double> row;
        double value = 0.0;
        while (fields >> value)
            row.push_back(value);
        if (row.size() == 18) rows.push_back(row);
    }
    return rows;
}

struct Model {
    gpr_atoms_t atoms = nullptr;
    gpr_model_t model = nullptr;
    int n_coords = 0;
    Model() = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model()
    {
        gpr_model_destroy(model);
        gpr_atoms_destroy(atoms);
    }
};

gpr_model_config_t shortFit()
{
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 60;
    return config;
}

void trainOn(Model& m, const Data& data,
             const gpr_model_config_t& config = shortFit())
{
    m.model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(m.model, nullptr);
    ASSERT_EQ(gpr_model_init(m.model, &config, m.atoms), GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(gpr_model_train(m.model, data.R.data(), data.E.data(),
                              data.G.data(), data.rows(), data.n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    m.n_coords = data.n_coords;
}

std::vector<std::vector<double>> mbTraining()
{
    std::vector<std::vector<double>> points;
    const double cx = -0.558, cy = 1.442;
    int k = 0;
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j, ++k)
            points.push_back(triatomic(kMbOffset, cx + 0.06 * i, cy + 0.06 * j,
                                       0.04 * ((k % 3) - 1)));
    return points;
}

std::vector<std::vector<double>> eckartTraining()
{
    std::vector<std::vector<double>> points;
    for (int i = -2; i <= 2; ++i)
        for (int j = -1; j <= 1; j += 2)
            points.push_back(triatomic(kEckartOffset, 0.15 * i, 0.08 * j,
                                       0.05 * ((i + j) % 2)));
    return points;
}

void trainTriatomic(Model& m, Oracle oracle,
                    const std::vector<std::vector<double>>& points)
{
    m.atoms = gpr_atoms_create_simple(3);
    ASSERT_NE(m.atoms, nullptr);
    ASSERT_NO_FATAL_FAILURE(trainOn(m, sample(oracle, points)));
}

void trainMullerBrown(Model& m)
{
    ASSERT_NO_FATAL_FAILURE(trainTriatomic(m, mullerBrown9, mbTraining()));
}

void trainEckart(Model& m)
{
    ASSERT_NO_FATAL_FAILURE(trainTriatomic(m, eckart9, eckartTraining()));
}

void trainBeads(Model& m)
{
    const auto rows = beadRows();
    ASSERT_EQ(rows.size(), 160U) << "set GPR_TEST_SOURCE_ROOT";
    std::vector<std::vector<double>> training;
    for (std::size_t r = 0; r < rows.size(); r += 10)
        training.push_back(rows[r]);
    m.atoms = gpr_atoms_create_simple(6);
    ASSERT_NE(m.atoms, nullptr);
    ASSERT_NO_FATAL_FAILURE(trainOn(m, sample(lj6, training)));
}

std::vector<double> mbQueries()
{
    return flatten({triatomic(kMbOffset, -0.55, 1.45, 0.01),
                    triatomic(kMbOffset, -0.60, 1.40, -0.02)});
}

std::vector<double> eckartQueries()
{
    return flatten({triatomic(kEckartOffset, 0.0, 0.0, 0.0),
                    triatomic(kEckartOffset, 0.1, 0.03, -0.02)});
}

std::vector<double> beadQueries()
{
    const auto rows = beadRows();
    std::vector<double> out;
    for (const std::size_t r: {5U, 75U, 155U})
        out.insert(out.end(), rows[r].begin(), rows[r].end());
    return out;
}

gpr_derivative_report_t freshReport()
{
    gpr_derivative_report_t report;
    std::memset(&report, 0, sizeof report);
    report.struct_size = sizeof report;
    return report;
}

std::vector<double> hessians(gpr_model_t model, const std::vector<double>& R,
                             int d, const gpr_derivative_options_t* options,
                             std::vector<double>* residuals = nullptr,
                             gpr_derivative_report_t* out_report = nullptr)
{
    const int n = static_cast<int>(R.size()) / d;
    std::vector<double> H(static_cast<std::size_t>(n) * d * d, -1.0);
    if (residuals) residuals->assign(static_cast<std::size_t>(n) * 6, -2.0);
    gpr_derivative_report_t report = freshReport();
    EXPECT_EQ(gpr_model_mean_hessian_batch(
                  model, options, R.data(), n, d, H.data(),
                  residuals ? residuals->data() : nullptr, &report),
              GPR_SUCCESS)
        << gpr_last_error();
    if (out_report) *out_report = report;
    return H;
}

Eigen::MatrixXd block(const std::vector<double>& H, int b, int d)
{
    return Eigen::Map<const RowMatrix>(
        H.data() + static_cast<std::size_t>(b) * d * d, d, d);
}

/// Joint covariance of the rows of R through the C API, of order
/// rows * (d + 1).
Eigen::MatrixXd jointCovariance(gpr_model_t model, const std::vector<double>& R,
                                int d,
                                gpr_derivative_report_t* out_report = nullptr)
{
    const int n = static_cast<int>(R.size()) / d;
    const int order = n * (d + 1);
    std::vector<double> cov(static_cast<std::size_t>(order) * order, -1.0);
    gpr_derivative_report_t report = freshReport();
    EXPECT_EQ(gpr_model_posterior_covariance_batch(model, nullptr, R.data(), n,
                                                   d, cov.data(), &report),
              GPR_SUCCESS)
        << gpr_last_error();
    if (out_report) *out_report = report;
    return Eigen::Map<const RowMatrix>(cov.data(), order, order);
}

std::vector<double> randomVectors(int count, unsigned seed)
{
    std::vector<double> out(static_cast<std::size_t>(count));
    unsigned state = seed;
    for (double& value: out) {
        state = state * 1664525U + 1013904223U;
        value = static_cast<double>(state >> 8) / 16777216.0 - 0.5;
    }
    return out;
}

class CapiPosteriorDerivatives : public ::testing::TestWithParam<int> {
protected:
    void SetUp() override
    {
        switch (GetParam()) {
            case 0:
                ASSERT_NO_FATAL_FAILURE(trainMullerBrown(m));
                queries = mbQueries();
                break;
            case 1:
                ASSERT_NO_FATAL_FAILURE(trainEckart(m));
                queries = eckartQueries();
                break;
            default:
                ASSERT_NO_FATAL_FAILURE(trainBeads(m));
                queries = beadQueries();
                break;
        }
        d = m.n_coords;
        n = static_cast<int>(queries.size()) / d;
    }
    Model m;
    std::vector<double> queries;
    int d = 0;
    int n = 0;
};

std::string caseName(const ::testing::TestParamInfo<int>& info)
{
    static const char* names[] = {"MullerBrown", "Eckart", "CbeBeads18"};
    return names[info.param];
}

TEST_P(CapiPosteriorDerivatives, HessianBatchIsSymmetricAndMatchesPointCall)
{
    const auto H = hessians(m.model, queries, d, nullptr);
    std::vector<double> single(static_cast<std::size_t>(d) * d);
    for (int b = 0; b < n; ++b) {
        ASSERT_EQ(gpr_model_predict_hessian(m.model, queries.data() + b * d,
                                            single.data(), d),
                  GPR_SUCCESS);
        const Eigen::MatrixXd hb = block(H, b, d);
        const Eigen::Map<const RowMatrix> point(single.data(), d, d);
        EXPECT_EQ(hb, hb.transpose());
        EXPECT_TRUE(hb.allFinite());
        // gpr_model_predict_hessian may take a fourth-order stencil of the
        // mean gradient when the fitted backend has no analytic contraction.
        EXPECT_LT((hb - point).norm(), 1e-6 * hb.norm()) << GetParam();
    }
}

TEST_P(CapiPosteriorDerivatives, ActionEqualsHessianTimesVector)
{
    const auto H = hessians(m.model, queries, d, nullptr);
    for (const int k: {1, 3, d}) {
        SCOPED_TRACE(k);
        const auto V = randomVectors(n * k * d, 17U + k);
        std::vector<double> Hv(V.size(), 0.0);
        gpr_derivative_report_t report = freshReport();
        ASSERT_EQ(gpr_model_mean_hessian_action_batch(
                      m.model, nullptr, queries.data(), n, d, V.data(), k,
                      Hv.data(), &report),
                  GPR_SUCCESS)
            << gpr_last_error();
        for (int b = 0; b < n; ++b) {
            const Eigen::MatrixXd hb = block(H, b, d);
            for (int i = 0; i < k; ++i) {
                const std::size_t at =
                    (static_cast<std::size_t>(b) * k + i) * d;
                const Eigen::VectorXd v =
                    Eigen::Map<const Eigen::VectorXd>(V.data() + at, d);
                const Eigen::VectorXd got =
                    Eigen::Map<const Eigen::VectorXd>(Hv.data() + at, d);
                EXPECT_LE((got - hb * v).norm(), 1e-12 * hb.norm() * v.norm());
            }
        }
    }
}

TEST_P(CapiPosteriorDerivatives, HessianMatchesCentralDifferenceOfMeanGradient)
{
    const auto H = hessians(m.model, queries, d, nullptr);
    std::vector<double> e(1), gp(static_cast<std::size_t>(d)),
        gm(static_cast<std::size_t>(d));
    for (int b = 0; b < n; ++b) {
        const Eigen::MatrixXd hb = block(H, b, d);
        // Error of each step; O(h^2) truncation shrinks it fourfold per
        // halving until roundoff (eps * norm(g) / h) takes over.
        double previous = std::numeric_limits<double>::infinity();
        for (const double h: {4e-3, 2e-3, 1e-3}) {
            Eigen::MatrixXd fd(d, d);
            for (int j = 0; j < d; ++j) {
                std::vector<double> x(queries.begin() + b * d,
                                      queries.begin() + (b + 1) * d);
                x[j] += h;
                ASSERT_EQ(gpr_model_predict(m.model, x.data(), e.data(),
                                            gp.data(), d),
                          GPR_SUCCESS);
                x[j] -= 2.0 * h;
                ASSERT_EQ(gpr_model_predict(m.model, x.data(), e.data(),
                                            gm.data(), d),
                          GPR_SUCCESS);
                for (int i = 0; i < d; ++i)
                    fd(i, j) = (gp[i] - gm[i]) / (2.0 * h);
            }
            const double error = (fd - hb).norm() / hb.norm();
            EXPECT_LT(error, 1e-3) << "h " << h;
            if (std::isfinite(previous) && previous > 1e-9)
                EXPECT_LT(error, 0.3 * previous) << "h " << h;
            previous = error;
        }
    }
}

TEST_P(CapiPosteriorDerivatives, PosteriorVarianceBatchMatchesPointVariance)
{
    std::vector<double> ve(static_cast<std::size_t>(n)),
        vg(static_cast<std::size_t>(n) * d);
    gpr_derivative_report_t report = freshReport();
    ASSERT_EQ(
        gpr_model_posterior_variance_batch(m.model, nullptr, queries.data(), n,
                                           d, ve.data(), vg.data(), &report),
        GPR_SUCCESS)
        << gpr_last_error();
    double peak = 0.0;
    int peak_at = -1;
    for (int b = 0; b < n; ++b) {
        double e = 0.0;
        std::vector<double> g(static_cast<std::size_t>(d));
        ASSERT_EQ(gpr_model_predict_variance(m.model, queries.data() + b * d,
                                             &e, g.data(), d),
                  GPR_SUCCESS);
        EXPECT_EQ(ve[b], e);
        for (int i = 0; i < d; ++i)
            EXPECT_EQ(vg[static_cast<std::size_t>(b) * d + i], g[i]);
        if (peak_at < 0 || std::sqrt(std::max(e, 0.0)) > peak) {
            peak = std::sqrt(std::max(e, 0.0));
            peak_at = b;
        }
    }
    EXPECT_EQ(report.n_points, n);
    EXPECT_EQ(report.max_energy_std, peak);
    EXPECT_EQ(report.max_energy_std_point, peak_at);
}

// One left vector and a two-column panel of (v, -v) are the same bilinear
// form. EXPECT_DOUBLE_EQ pins that identity to 4 ulps on the Eckart surface.

TEST_P(CapiPosteriorDerivatives,
       BilinearCovarianceIsSymmetricPsdAndMatchesTrace)
{
    const int kl = 2, kr = 2, pairs = kl * kr;
    const auto V = randomVectors(n * kl * d, 5U);
    const auto W = randomVectors(n * kr * d, 7U);
    std::vector<double> cov(static_cast<std::size_t>(n) * pairs * pairs);
    gpr_derivative_report_t report = freshReport();
    ASSERT_EQ(gpr_model_hessian_bilinear_covariance(
                  m.model, nullptr, queries.data(), n, d, V.data(), kl,
                  W.data(), kr, cov.data(), &report),
              GPR_SUCCESS)
        << gpr_last_error();
    for (int b = 0; b < n; ++b) {
        const Eigen::MatrixXd c = Eigen::Map<const RowMatrix>(
            cov.data() + static_cast<std::size_t>(b) * pairs * pairs, pairs,
            pairs);
        EXPECT_EQ(c, c.transpose());
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(c);
        EXPECT_GE(spectrum.eigenvalues().minCoeff(),
                  -1e-8 * spectrum.eigenvalues().cwiseAbs().maxCoeff());
        EXPECT_GT(c.diagonal().minCoeff(), 0.0);
    }

    // tr(A dH) for A = v v^T is v^T dH v, the bilinear pair (v, v); A = 2 v
    // v^T has four times its variance. Flipping the sign of v leaves (-v, -v)
    // identical and negates (-v, v).
    const auto U = randomVectors(n * d, 11U);
    std::vector<double> negU(U.size());
    for (std::size_t i = 0; i < U.size(); ++i)
        negU[i] = -U[i];
    std::vector<double> self(static_cast<std::size_t>(n));
    std::vector<double> self_neg(static_cast<std::size_t>(n));
    std::vector<double> cross_neg(static_cast<std::size_t>(n));
    ASSERT_EQ(gpr_model_hessian_bilinear_covariance(
                  m.model, nullptr, queries.data(), n, d, U.data(), 1, U.data(),
                  1, self.data(), &report),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_model_hessian_bilinear_covariance(
                  m.model, nullptr, queries.data(), n, d, negU.data(), 1,
                  negU.data(), 1, self_neg.data(), &report),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_model_hessian_bilinear_covariance(
                  m.model, nullptr, queries.data(), n, d, negU.data(), 1,
                  U.data(), 1, cross_neg.data(), &report),
              GPR_SUCCESS);
    for (int b = 0; b < n; ++b) {
        EXPECT_DOUBLE_EQ(self_neg[b], self[b]);
        EXPECT_DOUBLE_EQ(cross_neg[b], self[b]);
    }
    std::vector<double> two_left(static_cast<std::size_t>(n) * 2 * d);
    for (int b = 0; b < n; ++b) {
        for (int i = 0; i < d; ++i) {
            const double val = U[static_cast<std::size_t>(b * d + i)];
            two_left[static_cast<std::size_t>((b * 2 + 0) * d + i)] = val;
            two_left[static_cast<std::size_t>((b * 2 + 1) * d + i)] = -val;
        }
    }
    std::vector<double> two_cov(static_cast<std::size_t>(n) * 4);
    ASSERT_EQ(gpr_model_hessian_bilinear_covariance(
                  m.model, nullptr, queries.data(), n, d, two_left.data(), 2,
                  U.data(), 1, two_cov.data(), &report),
              GPR_SUCCESS);
    for (int b = 0; b < n; ++b) {
        const double* block = &two_cov[static_cast<std::size_t>(b) * 4];
        EXPECT_DOUBLE_EQ(block[0], self[b]);
        EXPECT_DOUBLE_EQ(block[3], self[b]);
        EXPECT_DOUBLE_EQ(block[1], -self[b]);
        EXPECT_DOUBLE_EQ(block[2], -self[b]);
    }
    for (const double step: {0.0, 1e-6}) {
        gpr_derivative_options_t step_opts = gpr_derivative_options_defaults();
        step_opts.variance_step = step;
        std::vector<double> self_step(static_cast<std::size_t>(n));
        ASSERT_EQ(gpr_model_hessian_bilinear_covariance(
                      m.model, &step_opts, queries.data(), n, d, U.data(), 1,
                      U.data(), 1, self_step.data(), &report),
                  GPR_SUCCESS);
        for (const double scale: {1.0, 2.0}) {
            std::vector<double> A(static_cast<std::size_t>(n) * d * d);
            for (int b = 0; b < n; ++b)
                for (int i = 0; i < d; ++i)
                    for (int j = 0; j < d; ++j)
                        A[(static_cast<std::size_t>(b) * d + i) * d + j] =
                            scale * U[static_cast<std::size_t>(b) * d + i] *
                            U[static_cast<std::size_t>(b) * d + j];
            std::vector<double> var(static_cast<std::size_t>(n));
            ASSERT_EQ(gpr_model_hessian_trace_variance(
                          m.model, &step_opts, queries.data(), n, d, A.data(),
                          var.data(), &report),
                      GPR_SUCCESS)
                << gpr_last_error();
            for (int b = 0; b < n; ++b)
                EXPECT_NEAR(var[b], scale * scale * self_step[b],
                            1e-8 * scale * scale * self_step[b]);
        }
    }
}

TEST_P(CapiPosteriorDerivatives, UnrepresentableCurvatureVarianceIsRefused)
{
    // The variance of v^T H v scales as norm(v)^4 and that of tr(A dH) as
    // norm(A)^2. Scales of 1e200 or 1e-200 push either past DBL_MAX or below
    // the normal range: a refusal, never inf, NaN or a flushed zero.
    const auto U = randomVectors(n * d, 29U);
    std::vector<double> reference(static_cast<std::size_t>(n));
    gpr_derivative_report_t report = freshReport();
    ASSERT_EQ(gpr_model_hessian_bilinear_covariance(
                  m.model, nullptr, queries.data(), n, d, U.data(), 1, U.data(),
                  1, reference.data(), &report),
              GPR_SUCCESS)
        << gpr_last_error();
    for (const double scale: {1e200, 1e-200}) {
        std::vector<double> V(U.size());
        for (std::size_t i = 0; i < U.size(); ++i)
            V[i] = scale * U[i];
        std::vector<double> cov(static_cast<std::size_t>(n), -7.0);
        EXPECT_EQ(gpr_model_hessian_bilinear_covariance(
                      m.model, nullptr, queries.data(), n, d, V.data(), 1,
                      V.data(), 1, cov.data(), &report),
                  GPR_ERR_UNSUPPORTED)
            << scale;
        EXPECT_NE(std::string(gpr_last_error()).find("double"),
                  std::string::npos)
            << gpr_last_error();
        for (const double value: cov)
            EXPECT_EQ(value, -7.0);

        std::vector<double> A(static_cast<std::size_t>(n) * d * d);
        for (int b = 0; b < n; ++b)
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    A[(static_cast<std::size_t>(b) * d + i) * d + j] =
                        scale * U[static_cast<std::size_t>(b) * d + i] *
                        U[static_cast<std::size_t>(b) * d + j];
        std::vector<double> var(static_cast<std::size_t>(n), -7.0);
        EXPECT_EQ(gpr_model_hessian_trace_variance(
                      m.model, nullptr, queries.data(), n, d, A.data(),
                      var.data(), &report),
                  GPR_ERR_UNSUPPORTED)
            << scale;
        for (const double value: var)
            EXPECT_EQ(value, -7.0);
    }
    for (const double value: reference)
        EXPECT_TRUE(std::isnormal(value)) << value;
}

TEST_P(CapiPosteriorDerivatives, CurvatureVarianceConvergesInTheStencilStep)
{
    const auto U = randomVectors(n * d, 23U);
    std::vector<double> values[3];
    const double steps[3] = {4e-3, 2e-3, 1e-3};
    for (int s = 0; s < 3; ++s) {
        gpr_derivative_options_t options = gpr_derivative_options_defaults();
        options.variance_step = steps[s];
        values[s].resize(static_cast<std::size_t>(n));
        gpr_derivative_report_t report = freshReport();
        ASSERT_EQ(gpr_model_hessian_bilinear_covariance(
                      m.model, &options, queries.data(), n, d, U.data(), 1,
                      U.data(), 1, values[s].data(), &report),
                  GPR_SUCCESS)
            << gpr_last_error();
    }
    for (int b = 0; b < n; ++b) {
        const double coarse = std::abs(values[0][b] - values[1][b]);
        const double fine = std::abs(values[1][b] - values[2][b]);
        EXPECT_LT(coarse, 1e-2 * values[2][b]);
        if (coarse > 1e-9 * values[2][b]) {
            EXPECT_GT(coarse / fine, 3.0);
            EXPECT_LT(coarse / fine, 5.0);
        }
    }
}

TEST_P(CapiPosteriorDerivatives, OutOfSupportFailsClosedWithTheLargestStd)
{
    std::vector<double> R = queries;
    // Stretched about its centroid: a rigid shift would stay in support.
    std::vector<double> far(queries.begin(), queries.begin() + d);
    Eigen::Map<Eigen::VectorXd> stretched(far.data(), d);
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (int a = 0; a < d / 3; ++a)
        centroid += stretched.segment<3>(3 * a);
    centroid /= d / 3;
    for (int a = 0; a < d / 3; ++a)
        stretched.segment<3>(3 * a) =
            centroid + 1.8 * (stretched.segment<3>(3 * a) - centroid);
    R.insert(R.end(), far.begin(), far.end());
    const int count = n + 1;
    std::vector<double> ve(static_cast<std::size_t>(count)),
        vg(static_cast<std::size_t>(count) * d);
    gpr_derivative_report_t report = freshReport();
    ASSERT_EQ(
        gpr_model_posterior_variance_batch(m.model, nullptr, R.data(), count, d,
                                           ve.data(), vg.data(), &report),
        GPR_SUCCESS);
    ASSERT_EQ(report.max_energy_std_point, n);
    double near = 0.0;
    for (int b = 0; b < n; ++b)
        near = std::max(near, std::sqrt(ve[b]));
    ASSERT_LT(near, report.max_energy_std);

    gpr_derivative_options_t options = gpr_derivative_options_defaults();
    options.max_energy_std = 0.5 * (near + report.max_energy_std);
    std::vector<double> H(static_cast<std::size_t>(count) * d * d, 7.5);
    gpr_derivative_report_t refused = freshReport();
    EXPECT_EQ(gpr_model_mean_hessian_batch(m.model, &options, R.data(), count,
                                           d, H.data(), nullptr, &refused),
              GPR_ERR_OUT_OF_SUPPORT);
    EXPECT_STREQ(gpr_status_name(GPR_ERR_OUT_OF_SUPPORT),
                 "GPR_ERR_OUT_OF_SUPPORT");
    EXPECT_EQ(gpr_last_status(), GPR_ERR_OUT_OF_SUPPORT);
    EXPECT_NE(std::string(gpr_last_error()).find("max_energy_std"),
              std::string::npos);
    EXPECT_EQ(refused.max_energy_std, report.max_energy_std);
    EXPECT_EQ(refused.max_energy_std_point, n);
    for (const double value: H)
        EXPECT_EQ(value, 7.5);

    // Below the threshold the same call succeeds.
    options.max_energy_std = 2.0 * report.max_energy_std;
    EXPECT_EQ(gpr_model_mean_hessian_batch(m.model, &options, R.data(), count,
                                           d, H.data(), nullptr, &refused),
              GPR_SUCCESS);
}

TEST_P(CapiPosteriorDerivatives, JointCovarianceIsSymmetricWithAPsdSpectrum)
{
    gpr_derivative_report_t report = freshReport();
    const Eigen::MatrixXd K = jointCovariance(m.model, queries, d, &report);
    const int order = n * (d + 1);
    ASSERT_EQ(K.rows(), order);
    ASSERT_EQ(K.cols(), order);
    ASSERT_TRUE(K.allFinite());
    EXPECT_EQ(K, K.transpose());
    // Every energy comes first.
    for (int b = 0; b < n; ++b)
        EXPECT_GT(K(b, b), 0.0) << b;
    EXPECT_GE(K.diagonal().minCoeff(), 0.0);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(K);
    ASSERT_EQ(spectrum.info(), Eigen::Success);
    EXPECT_GE(spectrum.eigenvalues().minCoeff(),
              -1e-8 * spectrum.eigenvalues().maxCoeff());

    // The report is the support check every call of the section shares.
    std::vector<double> ve(static_cast<std::size_t>(n)),
        vg(static_cast<std::size_t>(n) * d);
    gpr_derivative_report_t shared = freshReport();
    ASSERT_EQ(
        gpr_model_posterior_variance_batch(m.model, nullptr, queries.data(), n,
                                           d, ve.data(), vg.data(), &shared),
        GPR_SUCCESS);
    EXPECT_EQ(report.n_points, n);
    EXPECT_EQ(report.max_energy_std, shared.max_energy_std);
    EXPECT_EQ(report.max_energy_std_point, shared.max_energy_std_point);
}

// The curvature variance of gpr_model_hessian_bilinear_covariance is a
// central difference of the gradient process along w. For w a coordinate
// axis its two stencil points are x + h w and x - h w, so the same number
// is a^T K a on the joint covariance of those two points with
// a = +v / (2h) on the gradient channels of the first and -v / (2h) on
// those of the second. A matrix in another channel order fails this.
TEST_P(CapiPosteriorDerivatives, JointCovarianceContractsToTheCurvatureStencil)
{
    const double h = 1e-3;
    const int axis = 3;
    gpr_derivative_options_t options = gpr_derivative_options_defaults();
    options.variance_step = h;
    const auto V = randomVectors(n * d, 13U);
    std::vector<double> W(static_cast<std::size_t>(n) * d, 0.0);
    for (int b = 0; b < n; ++b)
        W[static_cast<std::size_t>(b) * d + axis] = 1.0;
    std::vector<double> reference(static_cast<std::size_t>(n));
    gpr_derivative_report_t report = freshReport();
    ASSERT_EQ(gpr_model_hessian_bilinear_covariance(
                  m.model, &options, queries.data(), n, d, V.data(), 1,
                  W.data(), 1, reference.data(), &report),
              GPR_SUCCESS)
        << gpr_last_error();
    for (int b = 0; b < n; ++b) {
        std::vector<double> ends(queries.begin() + b * d,
                                 queries.begin() + (b + 1) * d);
        ends.insert(ends.end(), queries.begin() + b * d,
                    queries.begin() + (b + 1) * d);
        ends[static_cast<std::size_t>(axis)] += h;
        ends[static_cast<std::size_t>(d + axis)] -= h;
        const Eigen::MatrixXd K = jointCovariance(m.model, ends, d);
        ASSERT_EQ(K.rows(), 2 * (d + 1));
        // Gradient column c of stencil point p is channel 2 * (1 + c) + p.
        Eigen::Matrix<long double, Eigen::Dynamic, 1> a =
            Eigen::Matrix<long double, Eigen::Dynamic, 1>::Zero(2 * (d + 1));
        for (int c = 0; c < d; ++c) {
            const long double weight =
                static_cast<long double>(
                    V[static_cast<std::size_t>(b) * d + c]) /
                (2.0L * h);
            a(2 * (1 + c)) = weight;
            a(2 * (1 + c) + 1) = -weight;
        }
        const double contracted =
            static_cast<double>(a.dot(K.cast<long double>() * a));
        const double expected = reference[static_cast<std::size_t>(b)];
        EXPECT_GT(expected, 0.0);
        EXPECT_NEAR(contracted, expected, 1e-8 * expected) << b;
    }
}

INSTANTIATE_TEST_SUITE_P(Surfaces, CapiPosteriorDerivatives,
                         ::testing::Values(0, 1, 2), caseName);

// The matrix for two new points and one observation, against the same
// posterior written out in extended precision at the fitted hyperparameters.
//
// With s = K^-1 k the covariance of the channels i and j is p_ij - k_i^T s_j.
// Its rounding, with the gamma of roundingUnit(), is at most
//
//   gamma scale^2 (tr(K) |s_i| |s_j| + |k_i|^T |s_j| + sqrt(p_ii p_jj)):
//
// the solve is exact for K + D with |D|_2 <= gamma tr(K), and no term of a
// prior entry exceeds the geometric mean of the two prior variances. The
// spectral backend drops the eigenvalues of the signal below 1e-6 of the noise
// variance. It then conditions on a matrix that is larger by at most that much
// in those directions, which moves the entry by |s_i| |s_j| times it, or by
// the amount itself where the point is an observation.
TEST(CapiPosteriorDerivativesApi, JointCovarianceMatchesADenseSolve)
{
    namespace reference = dense_joint_reference;
    using reference::Real;
    const Data data = sample(eckart9, eckartTraining());
    std::vector<double> Q = eckartQueries();
    Q.insert(Q.end(), data.R.begin(), data.R.begin() + data.n_coords);
    for (const int backend:
         {GPR_HSSVD_BACKEND_CHOLESKY, GPR_HSSVD_BACKEND_HSSVD}) {
        SCOPED_TRACE("backend " + std::to_string(backend));
        gpr_model_config_t config = shortFit();
        config.use_hssvd_backend = backend;
        Model m;
        m.atoms = gpr_atoms_create_simple(3);
        ASSERT_NO_FATAL_FAILURE(trainOn(m, data, config));
        const Eigen::MatrixXd K = jointCovariance(m.model, Q, data.n_coords);

        const reference::Posterior dense(data.R, data.E, data.G, data.n_coords,
                                         reference::fitted(m.model),
                                         config.sigma2, config.jitter_sigma2);
        const reference::Matrix expected = dense.jointCovariance(Q);
        const reference::Matrix k = dense.cross(Q);
        const reference::Matrix solved = dense.solve(k.transpose());
        const reference::Vector size = solved.colwise().norm().transpose();
        const reference::Vector prior =
            (expected / (dense.scale() * dense.scale()) + k * solved)
                .diagonal()
                .cwiseSqrt();
        const reference::Matrix rounding =
            reference::roundingUnit(dense) *
            (dense.covariance().trace() * size * size.transpose() +
             k.cwiseAbs() * solved.cwiseAbs() + prior * prior.transpose());
        const Real dropped =
            backend == GPR_HSSVD_BACKEND_HSSVD ? 1e-6L * dense.diagonal() : 0;
        const reference::Matrix truncation =
            dropped * (size * size.transpose()).array().max(Real(1)).matrix();
        const reference::Matrix bound =
            dense.scale() * dense.scale() * (rounding + truncation);

        ASSERT_EQ(K.rows(), expected.rows());
        ASSERT_EQ(K.cols(), expected.cols());
        for (Eigen::Index i = 0; i < K.rows(); ++i)
            for (Eigen::Index j = 0; j < K.cols(); ++j) {
                EXPECT_LE(std::abs(K(i, j) - expected(i, j)), bound(i, j))
                    << "channels " << i << " and " << j;
                // An error of this size in the correlation of the channels,
                // the noise in a variance or another order would be seen.
                EXPECT_LT(bound(i, j),
                          1e-4L * std::sqrt(expected(i, i) * expected(j, j)))
                    << "channels " << i << " and " << j;
            }
    }
}

// Rigid generators of a point, unnormalized, as in the primitives.
Eigen::MatrixXd rawGenerators(const Eigen::VectorXd& x)
{
    const Eigen::Index atoms = x.size() / 3;
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    for (Eigen::Index a = 0; a < atoms; ++a)
        centre += x.segment<3>(3 * a);
    centre /= static_cast<double>(atoms);
    Eigen::MatrixXd t = Eigen::MatrixXd::Zero(x.size(), 6);
    for (Eigen::Index a = 0; a < atoms; ++a)
        for (int k = 0; k < 3; ++k) {
            t(3 * a + k, k) = 1.0;
            Eigen::Vector3d axis = Eigen::Vector3d::Zero();
            axis(k) = 1.0;
            t.block<3, 1>(3 * a, 3 + k) =
                axis.cross(Eigen::Vector3d(x.segment<3>(3 * a) - centre));
        }
    return t;
}

TEST(CapiPosteriorDerivativesRigid, ResidualsFollowTheInvarianceIdentities)
{
    Model m;
    ASSERT_NO_FATAL_FAILURE(trainBeads(m));
    const auto R = beadQueries();
    const int d = 18, n = 3;
    std::vector<double> residuals;
    gpr_derivative_report_t report = freshReport();
    const auto H = hessians(m.model, R, d, nullptr, &residuals, &report);
    EXPECT_EQ(report.projected, 0);
    double max_t = 0.0, max_r = 0.0;
    for (int b = 0; b < n; ++b) {
        const Eigen::MatrixXd hb = block(H, b, d);
        const Eigen::VectorXd x =
            Eigen::Map<const Eigen::VectorXd>(R.data() + b * d, d);
        double e = 0.0;
        Eigen::VectorXd g(d);
        ASSERT_EQ(gpr_model_predict(m.model, x.data(), &e, g.data(), d),
                  GPR_SUCCESS);
        const Eigen::MatrixXd t = rawGenerators(x);
        for (int k = 0; k < 6; ++k) {
            const double value = residuals[static_cast<std::size_t>(b) * 6 + k];
            if (k < 3) {
                // A descriptor of inverse distances is translation invariant.
                EXPECT_LT(value, 1e-9 * hb.norm());
                max_t = std::max(max_t, value);
                continue;
            }
            // f(Qx) = f(x) gives H (Omega x) = Omega g for the generator
            // Omega of a rotation about the centroid.
            Eigen::VectorXd omega_g(d);
            Eigen::Vector3d axis = Eigen::Vector3d::Zero();
            axis(k - 3) = 1.0;
            for (int a = 0; a < 6; ++a)
                omega_g.segment<3>(3 * a) =
                    axis.cross(Eigen::Vector3d(g.segment<3>(3 * a)));
            const double expected = omega_g.norm() / t.col(k).norm();
            EXPECT_NEAR(value, expected, 1e-6 * (expected + hb.norm() * 1e-3));
            max_r = std::max(max_r, value);
        }
    }
    EXPECT_EQ(report.max_translation_residual, max_t);
    EXPECT_EQ(report.max_rotation_residual, max_r);

    // Projection is opt-in and removes every rigid direction.
    gpr_derivative_options_t options = gpr_derivative_options_defaults();
    options.project_rigid = 1;
    gpr_derivative_report_t projected_report = freshReport();
    const auto P =
        hessians(m.model, R, d, &options, nullptr, &projected_report);
    EXPECT_EQ(projected_report.projected, 1);
    EXPECT_EQ(projected_report.max_translation_residual, -1.0);
    for (int b = 0; b < n; ++b) {
        const Eigen::MatrixXd pb = block(P, b, d);
        const Eigen::VectorXd x =
            Eigen::Map<const Eigen::VectorXd>(R.data() + b * d, d);
        const Eigen::MatrixXd t = rawGenerators(x);
        EXPECT_EQ(pb, pb.transpose());
        for (int k = 0; k < 6; ++k)
            EXPECT_LT((pb * t.col(k)).norm(),
                      1e-12 * pb.norm() * t.col(k).norm());
        EXPECT_GT((pb - block(H, b, d)).norm(), 0.0);
    }

    // Actions with projection are P H P v.
    const auto V = randomVectors(n * 2 * d, 3U);
    std::vector<double> Hv(V.size());
    ASSERT_EQ(
        gpr_model_mean_hessian_action_batch(m.model, &options, R.data(), n, d,
                                            V.data(), 2, Hv.data(), nullptr),
        GPR_SUCCESS);
    for (int b = 0; b < n; ++b)
        for (int i = 0; i < 2; ++i) {
            const std::size_t at = (static_cast<std::size_t>(b) * 2 + i) * d;
            const Eigen::VectorXd v =
                Eigen::Map<const Eigen::VectorXd>(V.data() + at, d);
            const Eigen::VectorXd got =
                Eigen::Map<const Eigen::VectorXd>(Hv.data() + at, d);
            const Eigen::MatrixXd pb = block(P, b, d);
            EXPECT_LE((got - pb * v).norm(), 1e-12 * pb.norm() * v.norm());
        }
}

TEST(CapiPosteriorDerivativesRigid, CollinearSitesHaveNoRotationAboutTheirAxis)
{
    // Three collinear atoms: the rotation about the line moves nothing, so
    // its generator and residual are dropped (-1) while the other two stay.
    Model m;
    ASSERT_NO_FATAL_FAILURE(trainEckart(m));
    std::vector<double> line = {0.0, 0.0, 0.0, 2.0, 0.0, 0.0, -2.0, 0.0, 0.0};
    std::vector<double> residuals;
    gpr_derivative_report_t report = freshReport();
    hessians(m.model, line, 9, nullptr, &residuals, &report);
    EXPECT_EQ(residuals[3], -1.0);
    EXPECT_GE(residuals[4], 0.0);
    EXPECT_GE(residuals[5], 0.0);
    for (int k = 0; k < 3; ++k)
        EXPECT_GE(residuals[static_cast<std::size_t>(k)], 0.0);
    EXPECT_GE(report.max_rotation_residual, 0.0);
}

TEST(CapiPosteriorDerivativesApi, ArgumentsUnitsAndShortReports)
{
    Model m;
    ASSERT_NO_FATAL_FAILURE(trainEckart(m));
    const auto R = eckartQueries();
    const int d = 9, n = 2;
    std::vector<double> H(static_cast<std::size_t>(n) * d * d, 3.25);
    gpr_derivative_report_t report = freshReport();

    gpr_derivative_options_t options = gpr_derivative_options_defaults();
    EXPECT_EQ(options.struct_size, sizeof options);
    EXPECT_EQ(options.project_rigid, 0);
    options.energy_unit = GPR_ENERGY_UNIT_HARTREE;
    options.length_unit = GPR_LENGTH_UNIT_BOHR;
    ASSERT_EQ(gpr_model_mean_hessian_batch(m.model, &options, R.data(), n, d,
                                           H.data(), nullptr, &report),
              GPR_SUCCESS);
    EXPECT_EQ(report.energy_unit, GPR_ENERGY_UNIT_HARTREE);
    EXPECT_EQ(report.length_unit, GPR_LENGTH_UNIT_BOHR);
    EXPECT_EQ(report.n_points, n);
    // Tags only: the same bits as native units.
    const auto native = hessians(m.model, R, d, nullptr);
    EXPECT_EQ(H, native);

    options.energy_unit = 9;
    EXPECT_EQ(gpr_model_mean_hessian_batch(m.model, &options, R.data(), n, d,
                                           H.data(), nullptr, &report),
              GPR_ERR_INVALID_ARG);
    options = gpr_derivative_options_defaults();
    options.struct_size = 0;
    EXPECT_EQ(gpr_model_mean_hessian_batch(m.model, &options, R.data(), n, d,
                                           H.data(), nullptr, &report),
              GPR_ERR_INVALID_ARG);
    options = gpr_derivative_options_defaults();
    options.max_energy_std = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(gpr_model_mean_hessian_batch(m.model, &options, R.data(), n, d,
                                           H.data(), nullptr, &report),
              GPR_ERR_INVALID_ARG);

    // A field past an old caller's struct_size takes its default.
    options = gpr_derivative_options_defaults();
    options.project_rigid = 1;
    options.struct_size = offsetof(gpr_derivative_options_t, project_rigid);
    ASSERT_EQ(gpr_model_mean_hessian_batch(m.model, &options, R.data(), n, d,
                                           H.data(), nullptr, &report),
              GPR_SUCCESS);
    EXPECT_EQ(report.projected, 0);

    // A short report is written up to its size.
    gpr_derivative_report_t short_report;
    std::memset(&short_report, 0x5a, sizeof short_report);
    short_report.struct_size = offsetof(gpr_derivative_report_t, projected);
    ASSERT_EQ(gpr_model_mean_hessian_batch(m.model, nullptr, R.data(), n, d,
                                           H.data(), nullptr, &short_report),
              GPR_SUCCESS);
    EXPECT_EQ(short_report.n_points, n);
    gpr_derivative_report_t untouched;
    std::memset(&untouched, 0x5a, sizeof untouched);
    EXPECT_EQ(
        std::memcmp(&short_report.projected, &untouched.projected, sizeof(int)),
        0);
    short_report.struct_size = 0;
    EXPECT_EQ(gpr_model_mean_hessian_batch(m.model, nullptr, R.data(), n, d,
                                           H.data(), nullptr, &short_report),
              GPR_ERR_INVALID_ARG);

    // Non-finite points, wrong sizes, dead and untrained handles.
    std::vector<double> bad = R;
    bad[1] = std::numeric_limits<double>::infinity();
    std::fill(H.begin(), H.end(), 3.25);
    EXPECT_EQ(gpr_model_mean_hessian_batch(m.model, nullptr, bad.data(), n, d,
                                           H.data(), nullptr, &report),
              GPR_ERR_INVALID_ARG);
    for (const double value: H)
        EXPECT_EQ(value, 3.25);
    EXPECT_EQ(gpr_model_mean_hessian_batch(m.model, nullptr, R.data(), n, 6,
                                           H.data(), nullptr, &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_mean_hessian_batch(m.model, nullptr, R.data(), 0, d,
                                           H.data(), nullptr, &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_mean_hessian_batch(nullptr, nullptr, R.data(), n, d,
                                           H.data(), nullptr, &report),
              GPR_ERR_NULL_HANDLE);
    gpr_model_t untrained = gpr_model_create(GPR_MODEL_GP);
    EXPECT_EQ(gpr_model_mean_hessian_batch(untrained, nullptr, R.data(), n, d,
                                           H.data(), nullptr, &report),
              GPR_ERR_NOT_TRAINED);
    gpr_model_destroy(untrained);

    // A symmetric weight is required.
    std::vector<double> A(static_cast<std::size_t>(n) * d * d, 0.0);
    A[1] = 1.0;
    std::vector<double> var(static_cast<std::size_t>(n), 4.5);
    EXPECT_EQ(gpr_model_hessian_trace_variance(m.model, nullptr, R.data(), n, d,
                                               A.data(), var.data(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(var[0], 4.5);
}

TEST(CapiPosteriorDerivativesApi, CheckedVariantsMeasureEveryBuffer)
{
    Model m;
    ASSERT_NO_FATAL_FAILURE(trainEckart(m));
    const auto R = eckartQueries();
    const int d = 9, n = 2, k = 2;
    const std::size_t grid = static_cast<std::size_t>(n) * d;
    std::vector<double> H(grid * d), res(static_cast<std::size_t>(n) * 6);
    gpr_derivative_report_t report = freshReport();
    EXPECT_EQ(gpr_model_mean_hessian_batch_checked(
                  m.model, nullptr, R.data(), grid - 1, n, d, H.data(),
                  H.size(), nullptr, 0, &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("R holds"), std::string::npos);
    EXPECT_EQ(gpr_model_mean_hessian_batch_checked(
                  m.model, nullptr, R.data(), grid, n, d, H.data(),
                  H.size() - 1, nullptr, 0, &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_mean_hessian_batch_checked(
                  m.model, nullptr, R.data(), grid, n, d, H.data(), H.size(),
                  res.data(), res.size() - 1, &report),
              GPR_ERR_INVALID_ARG);
    ASSERT_EQ(gpr_model_mean_hessian_batch_checked(
                  m.model, nullptr, R.data(), grid, n, d, H.data(), H.size(),
                  res.data(), res.size(), &report),
              GPR_SUCCESS);
    EXPECT_EQ(H, hessians(m.model, R, d, nullptr));

    const auto V = randomVectors(static_cast<int>(grid) * k, 9U);
    std::vector<double> Hv(V.size());
    EXPECT_EQ(gpr_model_mean_hessian_action_batch_checked(
                  m.model, nullptr, R.data(), grid, n, d, V.data(),
                  V.size() - 1, k, Hv.data(), Hv.size(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_mean_hessian_action_batch_checked(
                  m.model, nullptr, R.data(), grid, n, d, V.data(), V.size(), k,
                  Hv.data(), Hv.size() - 1, &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_mean_hessian_action_batch_checked(
                  m.model, nullptr, R.data(), grid, n, d, V.data(), V.size(), k,
                  Hv.data(), Hv.size(), &report),
              GPR_SUCCESS);

    std::vector<double> cov(static_cast<std::size_t>(n) * k * k * k * k);
    EXPECT_EQ(gpr_model_hessian_bilinear_covariance_checked(
                  m.model, nullptr, R.data(), grid, n, d, V.data(), V.size(), k,
                  V.data(), V.size(), k, cov.data(), cov.size() - 1, &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_hessian_bilinear_covariance_checked(
                  m.model, nullptr, R.data(), grid, n, d, V.data(), V.size(), k,
                  V.data(), V.size() - 1, k, cov.data(), cov.size(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_hessian_bilinear_covariance_checked(
                  m.model, nullptr, R.data(), grid, n, d, V.data(), V.size(), k,
                  V.data(), V.size(), k, cov.data(), cov.size(), &report),
              GPR_SUCCESS);

    std::vector<double> A(grid * d, 0.0), var(static_cast<std::size_t>(n));
    for (int b = 0; b < n; ++b)
        for (int i = 0; i < d; ++i)
            A[(static_cast<std::size_t>(b) * d + i) * d + i] = 1.0;
    EXPECT_EQ(gpr_model_hessian_trace_variance_checked(
                  m.model, nullptr, R.data(), grid, n, d, A.data(),
                  A.size() - 1, var.data(), var.size(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_hessian_trace_variance_checked(
                  m.model, nullptr, R.data(), grid, n, d, A.data(), A.size(),
                  var.data(), var.size() - 1, &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_hessian_trace_variance_checked(
                  m.model, nullptr, R.data(), grid, n, d, A.data(), A.size(),
                  var.data(), var.size(), &report),
              GPR_SUCCESS);
    for (const double v: var)
        EXPECT_GT(v, 0.0);

    std::vector<double> ve(static_cast<std::size_t>(n)), vg(grid);
    EXPECT_EQ(gpr_model_posterior_variance_batch_checked(
                  m.model, nullptr, R.data(), grid, n, d, ve.data(),
                  ve.size() - 1, vg.data(), vg.size(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_posterior_variance_batch_checked(
                  m.model, nullptr, R.data(), grid, n, d, ve.data(), ve.size(),
                  vg.data(), vg.size() - 1, &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_posterior_variance_batch_checked(
                  m.model, nullptr, R.data(), grid, n, d, ve.data(), ve.size(),
                  vg.data(), vg.size(), &report),
              GPR_SUCCESS);
}

TEST(CapiPosteriorDerivativesApi, JointCovarianceRefusalsAndExtents)
{
    Model m;
    ASSERT_NO_FATAL_FAILURE(trainEckart(m));
    const auto R = eckartQueries();
    const int d = 9, n = 2, order = n * (d + 1);
    const std::size_t grid = static_cast<std::size_t>(n) * d;
    const std::size_t need = static_cast<std::size_t>(order) * order;
    std::vector<double> cov(need, 6.5);
    const auto untouched = [&cov] {
        return std::all_of(cov.begin(), cov.end(),
                           [](double value) { return value == 6.5; });
    };
    gpr_derivative_report_t report = freshReport();

    // Arguments, as for the variance batch.
    EXPECT_EQ(gpr_model_posterior_covariance_batch(m.model, nullptr, R.data(),
                                                   n, d, nullptr, &report),
              GPR_ERR_INVALID_ARG);
    std::vector<double> bad = R;
    bad[1] = std::numeric_limits<double>::infinity();
    EXPECT_EQ(gpr_model_posterior_covariance_batch(m.model, nullptr, bad.data(),
                                                   n, d, cov.data(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_posterior_covariance_batch(m.model, nullptr, R.data(),
                                                   n, 6, cov.data(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_posterior_covariance_batch(m.model, nullptr, R.data(),
                                                   0, d, cov.data(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_posterior_covariance_batch(nullptr, nullptr, R.data(),
                                                   n, d, cov.data(), &report),
              GPR_ERR_NULL_HANDLE);
    gpr_model_t untrained = gpr_model_create(GPR_MODEL_GP);
    EXPECT_EQ(gpr_model_posterior_covariance_batch(untrained, nullptr, R.data(),
                                                   n, d, cov.data(), &report),
              GPR_ERR_NOT_TRAINED);
    gpr_model_destroy(untrained);

    gpr_derivative_options_t options = gpr_derivative_options_defaults();
    options.energy_unit = 9;
    EXPECT_EQ(gpr_model_posterior_covariance_batch(m.model, &options, R.data(),
                                                   n, d, cov.data(), &report),
              GPR_ERR_INVALID_ARG);
    options = gpr_derivative_options_defaults();
    options.struct_size = 0;
    EXPECT_EQ(gpr_model_posterior_covariance_batch(m.model, &options, R.data(),
                                                   n, d, cov.data(), &report),
              GPR_ERR_INVALID_ARG);
    options = gpr_derivative_options_defaults();
    options.max_energy_std = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(gpr_model_posterior_covariance_batch(m.model, &options, R.data(),
                                                   n, d, cov.data(), &report),
              GPR_ERR_INVALID_ARG);
    gpr_derivative_report_t empty_report = freshReport();
    empty_report.struct_size = 0;
    EXPECT_EQ(gpr_model_posterior_covariance_batch(
                  m.model, nullptr, R.data(), n, d, cov.data(), &empty_report),
              GPR_ERR_INVALID_ARG);
    EXPECT_TRUE(untouched());

    // A threshold below the posterior spread fails closed with the report.
    options = gpr_derivative_options_defaults();
    options.max_energy_std = 1e-300;
    gpr_derivative_report_t refused = freshReport();
    EXPECT_EQ(gpr_model_posterior_covariance_batch(m.model, &options, R.data(),
                                                   n, d, cov.data(), &refused),
              GPR_ERR_OUT_OF_SUPPORT);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_OUT_OF_SUPPORT);
    EXPECT_NE(std::string(gpr_last_error()).find("max_energy_std"),
              std::string::npos);
    EXPECT_TRUE(untouched());
    EXPECT_EQ(refused.n_points, n);
    EXPECT_GT(refused.max_energy_std, 0.0);

    // Above it the call succeeds, and the unit tags are echoed.
    options.max_energy_std = 2.0 * refused.max_energy_std;
    options.energy_unit = GPR_ENERGY_UNIT_HARTREE;
    options.length_unit = GPR_LENGTH_UNIT_BOHR;
    ASSERT_EQ(gpr_model_posterior_covariance_batch(m.model, &options, R.data(),
                                                   n, d, cov.data(), &report),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(report.energy_unit, GPR_ENERGY_UNIT_HARTREE);
    EXPECT_EQ(report.length_unit, GPR_LENGTH_UNIT_BOHR);
    EXPECT_EQ(report.n_points, n);
    EXPECT_EQ(report.max_energy_std, refused.max_energy_std);
    const std::vector<double> plain = cov;
    EXPECT_FALSE(untouched());

    // The checked form measures both buffers before the library writes.
    std::fill(cov.begin(), cov.end(), 6.5);
    EXPECT_EQ(gpr_model_posterior_covariance_batch_checked(
                  m.model, nullptr, R.data(), grid - 1, n, d, cov.data(), need,
                  &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("R holds"), std::string::npos);
    EXPECT_EQ(gpr_model_posterior_covariance_batch_checked(
                  m.model, nullptr, R.data(), grid, n, d, cov.data(), need - 1,
                  &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("cov_out holds"),
              std::string::npos);
    // The order of one point per coordinate is not enough for the batch.
    EXPECT_EQ(gpr_model_posterior_covariance_batch_checked(
                  m.model, nullptr, R.data(), grid, n, d, cov.data(),
                  static_cast<std::size_t>(d + 1) * (d + 1), &report),
              GPR_ERR_INVALID_ARG);
    const int huge = std::numeric_limits<int>::max();
    EXPECT_EQ(gpr_model_posterior_covariance_batch_checked(
                  m.model, nullptr, R.data(), grid, huge, huge, cov.data(),
                  need, &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("overflows"),
              std::string::npos);
    EXPECT_EQ(
        gpr_model_posterior_covariance_batch_checked(
            m.model, nullptr, R.data(), grid, n, 0, cov.data(), need, &report),
        GPR_ERR_INVALID_ARG);
    EXPECT_TRUE(untouched());
    ASSERT_EQ(
        gpr_model_posterior_covariance_batch_checked(
            m.model, nullptr, R.data(), grid, n, d, cov.data(), need, &report),
        GPR_SUCCESS);
    EXPECT_EQ(cov, plain);
}

TEST(CapiPosteriorDerivativesApi, ConditionFixedAppendsWithoutRefitting)
{
    Model m;
    ASSERT_NO_FATAL_FAILURE(trainEckart(m));
    const int d = 9;
    const int before = gpr_model_n_observations(m.model);
    const int iterations = gpr_model_fit_iterations(m.model);
    const Data added =
        sample(eckart9, {triatomic(kEckartOffset, 0.05, 0.02, 0.01),
                         triatomic(kEckartOffset, -0.07, -0.03, 0.02)});
    const auto Q = eckartQueries();
    const int nq = 2;
    std::vector<double> e(nq), g(nq * d), ve(nq), vg(nq * d);
    std::vector<double> ve_before(nq), vg_before(nq * d);
    ASSERT_EQ(gpr_model_posterior_variance_batch(m.model, nullptr, Q.data(), nq,
                                                 d, ve_before.data(),
                                                 vg_before.data(), nullptr),
              GPR_SUCCESS);

    gpr_derivative_report_t report = freshReport();
    EXPECT_EQ(gpr_model_condition_fixed_checked(
                  m.model, nullptr, added.R.data(), added.R.size() - 1,
                  added.E.data(), added.E.size(), added.G.data(),
                  added.G.size(), added.rows(), Q.data(), Q.size(), nq, d,
                  e.data(), e.size(), g.data(), g.size(), ve.data(), ve.size(),
                  vg.data(), vg.size(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_n_observations(m.model), before);
    ASSERT_EQ(
        gpr_model_condition_fixed_checked(
            m.model, nullptr, added.R.data(), added.R.size(), added.E.data(),
            added.E.size(), added.G.data(), added.G.size(), added.rows(),
            Q.data(), Q.size(), nq, d, e.data(), e.size(), g.data(), g.size(),
            ve.data(), ve.size(), vg.data(), vg.size(), &report),
        GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(gpr_model_n_observations(m.model), before + added.rows());
    EXPECT_EQ(gpr_model_fit_iterations(m.model), iterations);
    EXPECT_EQ(report.n_points, nq);
    EXPECT_TRUE(report.factor_appended == 0 || report.factor_appended == 1);
    for (int q = 0; q < nq; ++q) {
        double pe = 0.0, pve = 0.0;
        std::vector<double> pg(d), pvg(d);
        ASSERT_EQ(gpr_model_predict_full(m.model, Q.data() + q * d, &pe,
                                         pg.data(), &pve, pvg.data(), d),
                  GPR_SUCCESS);
        EXPECT_EQ(e[q], pe);
        EXPECT_EQ(ve[q], pve);
        EXPECT_LT(ve[q], ve_before[q]);
        for (int i = 0; i < d; ++i) {
            EXPECT_EQ(g[q * d + i], pg[i]);
            EXPECT_EQ(vg[q * d + i], pvg[i]);
        }
    }

    // A query far from the data fails closed after the rows are appended.
    gpr_derivative_options_t options = gpr_derivative_options_defaults();
    options.max_energy_std = 1e-12;
    const Data more =
        sample(eckart9, {triatomic(kEckartOffset, 0.12, -0.01, 0.0)});
    std::fill(e.begin(), e.end(), 8.0);
    EXPECT_EQ(gpr_model_condition_fixed(m.model, &options, more.R.data(),
                                        more.E.data(), more.G.data(), 1,
                                        Q.data(), nq, d, e.data(), g.data(),
                                        ve.data(), vg.data(), &report),
              GPR_ERR_OUT_OF_SUPPORT);
    EXPECT_EQ(gpr_model_n_observations(m.model), before + added.rows() + 1);
    EXPECT_EQ(e[0], 8.0);
}

namespace {

void linearHvpCallback(int n_coords, const double* /*positions*/,
                       const double* vector, double* hv_out, void* user_data)
{
    const auto* H = static_cast<const double*>(user_data);
    Eigen::Map<Eigen::VectorXd>(hv_out, n_coords) =
        Eigen::Map<const RowMatrix>(H, n_coords, n_coords) *
        Eigen::Map<const Eigen::VectorXd>(vector, n_coords);
}

void nanHvpCallback(int n_coords, const double* /*positions*/,
                    const double* /*vector*/, double* hv_out, void* /*data*/)
{
    for (int i = 0; i < n_coords; ++i)
        hv_out[i] = std::numeric_limits<double>::quiet_NaN();
}

}  // namespace

TEST(CapiPosteriorDerivativesApi, ConditionFixedHessianFailBeforeAndSuccess)
{
    Model m;
    ASSERT_NO_FATAL_FAILURE(trainEckart(m));
    const int d = 9;
    const int before = gpr_model_n_observations(m.model);
    const Data one = sample(eckart9, {triatomic(kEckartOffset, 0.0, 0.0, 0.0)});
    const Data two =
        sample(eckart9, {triatomic(kEckartOffset, 0.05, 0.02, 0.01),
                         triatomic(kEckartOffset, -0.07, -0.03, 0.02)});
    const auto Q = eckartQueries();
    const int nq = 2;
    std::vector<double> e(nq, 7.0), g(nq * d, 7.0), ve(nq, 7.0),
        vg(nq * d, 7.0);
    gpr_derivative_report_t report = freshReport();

    std::vector<double> H(d * d, 0.0);
    for (int i = 0; i < d; ++i)
        H[i * d + i] = static_cast<double>(i + 1);

    // Fail-before: short H_new_len extent.
    EXPECT_EQ(gpr_model_condition_fixed_hessian_checked(
                  m.model, nullptr, one.R.data(), one.R.size(), one.E.data(),
                  one.E.size(), one.G.data(), one.G.size(), 1, H.data(),
                  H.size() - 1, nullptr, nullptr, Q.data(), Q.size(), nq, d,
                  e.data(), e.size(), g.data(), g.size(), ve.data(), ve.size(),
                  vg.data(), vg.size(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_n_observations(m.model), before);
    EXPECT_EQ(e[0], 7.0);

    // Fail-before: both H_new and hvp provided.
    EXPECT_EQ(gpr_model_condition_fixed_hessian(
                  m.model, nullptr, one.R.data(), one.E.data(), one.G.data(), 1,
                  H.data(), linearHvpCallback, H.data(), Q.data(), nq, d,
                  e.data(), g.data(), ve.data(), vg.data(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_n_observations(m.model), before);
    EXPECT_EQ(e[0], 7.0);

    // Fail-before: n_new != 1 with Hessian or HVP.
    EXPECT_EQ(gpr_model_condition_fixed_hessian(
                  m.model, nullptr, two.R.data(), two.E.data(), two.G.data(), 2,
                  H.data(), nullptr, nullptr, Q.data(), nq, d, e.data(),
                  g.data(), ve.data(), vg.data(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_n_observations(m.model), before);

    // Fail-before: non-finite Hessian entry.
    std::vector<double> bad_h = H;
    bad_h[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(gpr_model_condition_fixed_hessian(
                  m.model, nullptr, one.R.data(), one.E.data(), one.G.data(), 1,
                  bad_h.data(), nullptr, nullptr, Q.data(), nq, d, e.data(),
                  g.data(), ve.data(), vg.data(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_n_observations(m.model), before);

    // Fail-before: asymmetric Hessian.
    std::vector<double> asym_h = H;
    asym_h[1] = 0.5;
    EXPECT_EQ(gpr_model_condition_fixed_hessian(
                  m.model, nullptr, one.R.data(), one.E.data(), one.G.data(), 1,
                  asym_h.data(), nullptr, nullptr, Q.data(), nq, d, e.data(),
                  g.data(), ve.data(), vg.data(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_n_observations(m.model), before);
    EXPECT_EQ(e[0], 7.0);

    // Fail-before: asymmetric HVP callback.
    EXPECT_EQ(gpr_model_condition_fixed_hessian(
                  m.model, nullptr, one.R.data(), one.E.data(), one.G.data(), 1,
                  nullptr, linearHvpCallback, asym_h.data(), Q.data(), nq, d,
                  e.data(), g.data(), ve.data(), vg.data(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_n_observations(m.model), before);
    EXPECT_EQ(e[0], 7.0);

    // Fail-before: non-finite HVP callback.
    EXPECT_EQ(gpr_model_condition_fixed_hessian(
                  m.model, nullptr, one.R.data(), one.E.data(), one.G.data(), 1,
                  nullptr, nanHvpCallback, nullptr, Q.data(), nq, d, e.data(),
                  g.data(), ve.data(), vg.data(), &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_n_observations(m.model), before);
    EXPECT_EQ(e[0], 7.0);

    // Valid symmetric Hessian succeeds and appends the observation.
    ASSERT_EQ(gpr_model_condition_fixed_hessian_checked(
                  m.model, nullptr, one.R.data(), one.R.size(), one.E.data(),
                  one.E.size(), one.G.data(), one.G.size(), 1, H.data(),
                  H.size(), nullptr, nullptr, Q.data(), Q.size(), nq, d,
                  e.data(), e.size(), g.data(), g.size(), ve.data(), ve.size(),
                  vg.data(), vg.size(), &report),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(gpr_model_n_observations(m.model), before + 1);
    EXPECT_NE(e[0], 7.0);
}

TEST(CapiPosteriorDerivativesApi, ConcurrentCallsOnOneModelAreBitIdentical)
{
    Model m;
    ASSERT_NO_FATAL_FAILURE(trainBeads(m));
    const auto R = beadQueries();
    const auto reference = hessians(m.model, R, 18, nullptr);
    const auto V = randomVectors(3 * 4 * 18, 13U);
    std::vector<double> reference_hv(V.size());
    ASSERT_EQ(gpr_model_mean_hessian_action_batch(m.model, nullptr, R.data(), 3,
                                                  18, V.data(), 4,
                                                  reference_hv.data(), nullptr),
              GPR_SUCCESS);
    constexpr int kThreads = 4;
    std::vector<std::vector<double>> got(kThreads), got_hv(kThreads);
    std::vector<int> status(kThreads, -1000), status_hv(kThreads, -1000);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t)
        threads.emplace_back([&, t] {
            for (int repeat = 0; repeat < 3; ++repeat) {
                got[t].assign(reference.size(), 0.0);
                status[t] = gpr_model_mean_hessian_batch(
                    m.model, nullptr, R.data(), 3, 18, got[t].data(), nullptr,
                    nullptr);
                got_hv[t].assign(V.size(), 0.0);
                status_hv[t] = gpr_model_mean_hessian_action_batch(
                    m.model, nullptr, R.data(), 3, 18, V.data(), 4,
                    got_hv[t].data(), nullptr);
                if (status[t] != GPR_SUCCESS || got[t] != reference) return;
            }
        });
    for (auto& thread: threads)
        thread.join();
    for (int t = 0; t < kThreads; ++t) {
        EXPECT_EQ(status[t], GPR_SUCCESS);
        EXPECT_EQ(status_hv[t], GPR_SUCCESS);
        EXPECT_EQ(got[t], reference);
        EXPECT_EQ(got_hv[t], reference_hv);
    }

    // A second model trained on the same data gives the same bits.
    Model twin;
    ASSERT_NO_FATAL_FAILURE(trainBeads(twin));
    EXPECT_EQ(hessians(twin.model, R, 18, nullptr), reference);
}

TEST(CapiPosteriorDerivativesApi, LinalgThreadCountKeepsTheHessian)
{
    Model m;
    ASSERT_NO_FATAL_FAILURE(trainBeads(m));
    const auto R = beadQueries();
    ASSERT_EQ(gpr_set_linalg_threads(1), GPR_SUCCESS);
    const auto serial = hessians(m.model, R, 18, nullptr);
    ASSERT_EQ(gpr_set_linalg_threads(4), GPR_SUCCESS);
    const auto threaded = hessians(m.model, R, 18, nullptr);
    ASSERT_EQ(gpr_set_linalg_threads(1), GPR_SUCCESS);
    EXPECT_EQ(threaded, serial);
}

// Native twin: condition at fixed hyperparameters equals a fresh factor of
// the combined rows at the same hyperparameters.
gpr::AtomsConfiguration movingAtoms(int n)
{
    gpr::AtomsConfiguration geometry;
    geometry.n_pt = 1;
    geometry.pairtype.resize(1, 1);
    geometry.pairtype.setZero();
    geometry.atoms_mov.type.resize(1, n);
    geometry.atoms_mov.type.setZero();
    geometry.is_frozen.resize(1, n);
    geometry.is_frozen.setConstant(MOVING_ATOM);
    geometry.atomicNrs.resize(1, n);
    geometry.atomicNrs.setOnes();
    geometry.id.resize(1, n);
    for (int i = 0; i < n; ++i)
        geometry.id(0, i) = i;
    return geometry;
}

gpr::Observation observation(const Data& data)
{
    gpr::Observation obs;
    obs.R = Eigen::Map<const gpr::FieldMatrixd>(data.R.data(), data.rows(),
                                                data.n_coords);
    obs.E.resize(data.rows(), 1);
    for (int i = 0; i < data.rows(); ++i)
        obs.E(i, 0) = data.E[static_cast<std::size_t>(i)];
    obs.G = Eigen::Map<const gpr::FieldMatrixd>(data.G.data(), data.rows(),
                                                data.n_coords);
    return obs;
}

void initializeNative(gpr::GaussianProcessRegression& gp,
                      const gpr::AtomsConfiguration& geometry, bool hssvd)
{
    const gpr_model_config_t config = gpr_model_config_defaults();
    gpr::InputParameters params;
    params.gp_sigma2.value = config.sigma2;
    params.sigma2.value = config.sigma2;
    params.jitter_sigma2.value = config.jitter_sigma2;
    params.magnSigma2.value = config.magn_sigma2;
    params.constSigma2.value = config.const_sigma2;
    params.prior_mu.value = config.prior_mu;
    params.prior_nu.value = config.prior_nu;
    params.prior_s2.value = config.prior_s2;
    params.max_iter.value = 60;
    params.tolerance_func.value = config.tol_func;
    params.tolerance_sol.value = config.tol_sol;
    params.report_level.value = 0;
    params.optimization_alg.value = "SCG_opt";
    gp.initialize(params, geometry);
    gp.setUseZBLPriorMean(false);
    gp.setUseFFPriorMean(false);
    gp.setHssvdBackend(hssvd);
}

// Parameter: whether the HS-SVD backend is on. A Cholesky fit borders its
// factor in place; the HS-SVD fit is refactored at the same
// hyperparameters. Both must equal a fresh fixed-hyperparameter fit.
class ConditionFixedBackends : public ::testing::TestWithParam<bool> { };

TEST_P(ConditionFixedBackends, EqualsAFreshFixedHyperparameterFit)
{
    const bool hssvd = GetParam();
    const auto rows = beadRows();
    ASSERT_EQ(rows.size(), 160U);
    std::vector<std::vector<double>> first, second;
    for (std::size_t r = 0; r < rows.size(); r += 10)
        first.push_back(rows[r]);
    for (const std::size_t r: {33U, 97U, 121U})
        second.push_back(rows[r]);
    const Data d1 = sample(lj6, first);
    const Data d2 = sample(lj6, second);
    const auto geometry = movingAtoms(6);

    gpr::GaussianProcessRegression conditioned;
    initializeNative(conditioned, geometry, hssvd);
    gpr::Observation training = observation(d1);
    conditioned.setHyperparameters(training, geometry);
    conditioned.optimize(training);
    ASSERT_TRUE(conditioned.isDecomposedSuccessfully());

    const auto queries_flat = beadQueries();
    const Eigen::MatrixXd queries =
        Eigen::Map<const RowMatrix>(queries_flat.data(), 3, 18);
    const std::size_t appends_before =
        conditioned.incrementalCholeskyUpdatesForTesting();
    Eigen::VectorXd e, ve;
    Eigen::MatrixXd g, vg;
    const auto report = gpr::posterior::conditionFixed(
        conditioned, training, observation(d2), queries, {}, e, g, ve, vg);
    ASSERT_TRUE(report.ok()) << report.message;
    EXPECT_EQ(training.R.rows(), d1.rows() + d2.rows());
    EXPECT_EQ(report.factor_appended, hssvd ? 0 : 1);
    EXPECT_EQ(conditioned.incrementalCholeskyUpdatesForTesting(),
              appends_before + (hssvd ? 0U : 1U));

    gpr::GaussianProcessRegression fresh;
    initializeNative(fresh, geometry, hssvd);
    gpr::Observation first_rows = observation(d1);
    // Output scaling follows the first rows, as for the conditioned model;
    // the full data are then factored from scratch at copied
    // hyperparameters.
    fresh.setHyperparameters(first_rows, geometry);
    fresh.sexpat_cov_func->setParameters(
        conditioned.sexpat_cov_func->combineParameters());
    fresh.getConstantCovarianceFunction().setConstSigma2(
        conditioned.getConstantCovarianceFunction().getConstSigma2());
    fresh.getLikGaussian().setSigma2(conditioned.getLikGaussian().getSigma2());
    ASSERT_EQ(fresh.outputScale(), conditioned.outputScale());
    fresh.updateModelWithFullData(training);
    ASSERT_TRUE(fresh.isDecomposedSuccessfully());
    EXPECT_EQ(fresh.incrementalCholeskyUpdatesForTesting(), 0U);
    for (Eigen::Index q = 0; q < queries.rows(); ++q) {
        gpr::Observation mean, var;
        mean.R = queries.row(q);
        var.R = queries.row(q);
        fresh.calculatePotentialDispatched(mean);
        fresh.calculateVarianceDispatched(var);
        EXPECT_NEAR(e(q), mean.E(0, 0), 1e-10 * (1.0 + std::abs(mean.E(0, 0))));
        EXPECT_LT((g.row(q) - mean.G.row(0)).norm(),
                  1e-10 * (1.0 + mean.G.norm()));
        EXPECT_NEAR(ve(q), var.E(0, 0), 1e-10 * (1e-12 + var.E(0, 0)));
        EXPECT_LT((vg.row(q) - var.G.row(0)).norm(),
                  1e-10 * (1e-12 + var.G.norm()));
    }
}

INSTANTIATE_TEST_SUITE_P(PosteriorDerivativesCore, ConditionFixedBackends,
                         ::testing::Values(false, true),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return std::string(info.param ? "Hssvd"
                                                           : "Cholesky");
                         });

// A bead model whose reported energy variance is the posterior's times
// `calibration`: a negative factor gives a materially negative variance, a
// tiny negative one a round-off negative.
void trainCalibratedBeads(gpr::GaussianProcessRegression& gp,
                          Eigen::MatrixXd& queries)
{
    const auto rows = beadRows();
    std::vector<std::vector<double>> first;
    for (std::size_t r = 0; r < rows.size(); r += 10)
        first.push_back(rows[r]);
    const auto geometry = movingAtoms(6);
    initializeNative(gp, geometry, false);
    gpr::Observation training = observation(sample(lj6, first));
    gp.setHyperparameters(training, geometry);
    gp.optimize(training);
    ASSERT_TRUE(gp.isDecomposedSuccessfully());
    const auto queries_flat = beadQueries();
    queries = Eigen::Map<const RowMatrix>(queries_flat.data(), 3, 18);
}

TEST(PosteriorDerivativesCore, NegativeEnergyVarianceIsNeverInSupport)
{
    gpr::GaussianProcessRegression gp;
    Eigen::MatrixXd queries;
    trainCalibratedBeads(gp, queries);
    const Eigen::MatrixXd point = queries.topRows(1);
    gpr::posterior::DerivativeOptions options;
    options.max_energy_std = 1e-300;
    std::vector<Eigen::MatrixXd> hessians;
    ASSERT_EQ(gpr::posterior::meanHessians(gp, point, options, hessians).status,
              gpr::posterior::DerivativeStatus::OutOfSupport);

    gp.setHssvdVarianceCalibrationFactorForTesting(-1.0);
    gpr::Observation probe;
    probe.R = point;
    gp.calculateVarianceDispatched(probe);
    ASSERT_LT(probe.E(0, 0), 0.0);
    const auto refused =
        gpr::posterior::meanHessians(gp, point, options, hessians);
    EXPECT_EQ(refused.status, gpr::posterior::DerivativeStatus::Unsupported)
        << refused.message;
    std::vector<Eigen::VectorXd> variances;
    const Eigen::MatrixXd direction = Eigen::MatrixXd::Ones(1, 18);
    EXPECT_EQ(gpr::posterior::hessianBilinearVariances(gp, point, {direction},
                                                       {}, variances)
                  .status,
              gpr::posterior::DerivativeStatus::Unsupported);

    // Round-off below the prior scale reads as zero, so as in support.
    gp.setHssvdVarianceCalibrationFactorForTesting(-1e-14);
    const auto roundoff =
        gpr::posterior::meanHessians(gp, point, options, hessians);
    ASSERT_TRUE(roundoff.ok()) << roundoff.message;
    EXPECT_EQ(roundoff.max_energy_std, 0.0);
}

// Rank-one negative semidefinite active kernel on the gradient channels,
// -magnitude s(x) s(y) with s the side of `center` along `axis` within
// `radius`, and zero elsewhere. It leaves the training rows and the energy
// at `center` alone and makes a central-difference stencil along `axis`
// materially negative.
class SignedStencilKernel final : public gpr::KernelOperator {
public:
    SignedStencilKernel(Eigen::VectorXd center, Eigen::VectorXd axis,
                        double radius, double magnitude)
        : center_(std::move(center)),
          axis_(std::move(axis)),
          radius_(radius),
          magnitude_(magnitude)
    {
    }

    Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                    const Eigen::MatrixXd& right,
                                    Eigen::Index left_channel,
                                    Eigen::Index right_channel) const override
    {
        Eigen::MatrixXd out = Eigen::MatrixXd::Zero(left.rows(), right.rows());
        if (left_channel < 0 || right_channel < 0) return out;
        for (Eigen::Index i = 0; i < left.rows(); ++i)
            for (Eigen::Index j = 0; j < right.rows(); ++j)
                out(i, j) =
                    -magnitude_ * side(left.row(i)) * side(right.row(j));
        return out;
    }

private:
    double side(const Eigen::RowVectorXd& x) const
    {
        const Eigen::VectorXd offset = x.transpose() - center_;
        if (offset.norm() > radius_) return 0.0;
        const double along = offset.dot(axis_);
        return along > 0.0 ? 1.0 : (along < 0.0 ? -1.0 : 0.0);
    }

    Eigen::VectorXd center_;
    Eigen::VectorXd axis_;
    double radius_;
    double magnitude_;
};

TEST(PosteriorDerivativesCore, NegativeCurvatureVarianceIsRefusedNotZero)
{
    const auto rows = beadRows();
    std::vector<std::vector<double>> first, second;
    for (std::size_t r = 0; r < rows.size(); r += 10)
        first.push_back(rows[r]);
    for (const std::size_t r: {33U, 97U, 121U})
        second.push_back(rows[r]);
    const auto geometry = movingAtoms(6);
    gpr::GaussianProcessRegression gp;
    initializeNative(gp, geometry, false);
    gpr::Observation training = observation(sample(lj6, first));
    gp.setHyperparameters(training, geometry);
    gp.optimize(training);
    ASSERT_TRUE(gp.isDecomposedSuccessfully());
    gpr::Observation full = training;
    full.append(observation(sample(lj6, second)));

    const auto queries_flat = beadQueries();
    const Eigen::VectorXd center =
        Eigen::Map<const Eigen::VectorXd>(queries_flat.data(), 18);
    const Eigen::MatrixXd point = center.transpose();
    const Eigen::VectorXd axis = Eigen::VectorXd::Ones(18) / std::sqrt(18.0);
    const Eigen::MatrixXd direction = axis.transpose();
    const Eigen::MatrixXd weight = axis * axis.transpose();

    // The kernel's magnitude is the largest prior gradient variance at the
    // point, so the stencil's negative part is at its prior scale.
    aux::AuxiliaryFunctionality aux_func;
    const gpr::Coord at = point;
    gpr::EigenMatrix joint_rows, prior;
    Eigen::VectorXd indices;
    aux_func.assembleMatrixOfRepetitiveCoordinates(at, joint_rows, indices);
    gp.evaluateCovarianceMatrix(joint_rows, joint_rows, indices, indices, prior,
                                true);
    const double magnitude = prior.diagonal().tail(18).maxCoeff() *
                             gp.outputScale() * gp.outputScale();
    ASSERT_GT(magnitude, 0.0);
    const double step = gpr::posterior::defaultVarianceStep();
    ASSERT_TRUE(gp.conditionActivePosterior(
        full, std::make_shared<SignedStencilKernel>(center, axis, 10.0 * step,
                                                    magnitude)));

    gpr::posterior::DerivativeOptions options;
    std::vector<Eigen::VectorXd> variances;
    const auto bilinear = gpr::posterior::hessianBilinearVariances(
        gp, point, {direction}, options, variances);
    EXPECT_EQ(bilinear.status, gpr::posterior::DerivativeStatus::Unsupported)
        << (variances.empty() ? std::string("no variances")
                              : std::to_string(variances[0](0)));
    Eigen::VectorXd trace;
    const auto traced = gpr::posterior::hessianTraceVariance(
        gp, point, {weight}, options, trace);
    EXPECT_EQ(traced.status, gpr::posterior::DerivativeStatus::Unsupported)
        << (trace.size() ? std::to_string(trace(0)) : std::string("no trace"));
    std::vector<Eigen::MatrixXd> covariance;
    const auto pairs = gpr::posterior::hessianBilinearCovariance(
        gp, point, {direction}, {direction}, options, covariance);
    EXPECT_EQ(pairs.status, gpr::posterior::DerivativeStatus::Unsupported)
        << (covariance.empty() ? std::string("no covariance")
                               : std::to_string(covariance[0](0, 0)));
}

/// Background-kernel prior variance of every joint channel at the rows of
/// `positions`, in physical units: the scale of the round-off of a
/// posterior covariance entry.
Eigen::VectorXd priorDiagonal(gpr::GaussianProcessRegression& gp,
                              const Eigen::MatrixXd& positions)
{
    const Eigen::Index n = positions.rows();
    const Eigen::Index channels = positions.cols() + 1;
    Eigen::VectorXd out(n * channels);
    const double scale2 = gp.outputScale() * gp.outputScale();
    aux::AuxiliaryFunctionality layout;
    for (Eigen::Index p = 0; p < n; ++p) {
        const gpr::Coord row = positions.row(p);
        gpr::EigenMatrix rows, prior;
        Eigen::VectorXd indices;
        layout.assembleMatrixOfRepetitiveCoordinates(row, rows, indices);
        gp.evaluateCovarianceMatrix(rows, rows, indices, indices, prior,
                                    /*serial_per_rank=*/true);
        for (Eigen::Index c = 0; c < channels; ++c)
            out(c * n + p) = prior(c, c) * scale2;
    }
    return out;
}

// Parameter: whether the HS-SVD backend is on. Three bead geometries, so
// the joint covariance has 3 * 19 channels.
class JointCovarianceBackends : public ::testing::TestWithParam<bool> {
protected:
    void SetUp() override
    {
        const auto rows = beadRows();
        ASSERT_EQ(rows.size(), 160U) << "set GPR_TEST_SOURCE_ROOT";
        std::vector<std::vector<double>> first;
        for (std::size_t r = 0; r < rows.size(); r += 10)
            first.push_back(rows[r]);
        const auto geometry = movingAtoms(6);
        initializeNative(gp, geometry, GetParam());
        gpr::Observation training = observation(sample(lj6, first));
        gp.setHyperparameters(training, geometry);
        gp.optimize(training);
        ASSERT_TRUE(gp.isDecomposedSuccessfully());
        const auto queries_flat = beadQueries();
        queries = Eigen::Map<const RowMatrix>(queries_flat.data(), 3, 18);
    }
    gpr::GaussianProcessRegression gp;
    Eigen::MatrixXd queries;
};

TEST_P(JointCovarianceBackends, ContractsToTheFunctionalVariance)
{
    Eigen::MatrixXd K;
    const auto report =
        gpr::posterior::posteriorJointCovariance(gp, queries, {}, K);
    ASSERT_TRUE(report.ok()) << report.message;
    const Eigen::Index order = queries.rows() * (queries.cols() + 1);
    ASSERT_EQ(K.rows(), order);
    ASSERT_EQ(K.cols(), order);
    EXPECT_EQ(report.n_points, 3);
    gpr::EigenMatrix direct;
    gp.calculateObservationPosteriorCovariance(queries, direct);
    EXPECT_EQ(K, direct);
    EXPECT_EQ(K, K.transpose());

    // w^T K w against the model's own contraction, to the round-off of the
    // prior the two subtract from.
    const Eigen::VectorXd prior = priorDiagonal(gp, queries);
    for (const unsigned seed: {3U, 17U, 29U, 41U}) {
        const auto flat = randomVectors(static_cast<int>(order), seed);
        const Eigen::VectorXd w =
            Eigen::Map<const Eigen::VectorXd>(flat.data(), order);
        const double contracted = static_cast<double>(w.cast<long double>().dot(
            K.cast<long double>() * w.cast<long double>()));
        const double root = w.cwiseAbs().dot(prior.cwiseSqrt());
        EXPECT_NEAR(gp.calculateObservationFunctionalVariance(queries, w),
                    contracted, 1e-9 * root * root)
            << "seed " << seed;
        EXPECT_GE(contracted, -1e-9 * root * root) << "seed " << seed;
    }
}

// The diagonal is the latent variance before calibration. The reported
// variance of posteriorVariances is that diagonal plus the likelihood
// noise under the predictive convention, times the calibration factor.
TEST_P(JointCovarianceBackends, DiagonalIsTheLatentUncalibratedVariance)
{
    using Convention = gpr::GaussianProcessRegression::VarianceConvention;
    Eigen::MatrixXd K;
    ASSERT_TRUE(
        gpr::posterior::posteriorJointCovariance(gp, queries, {}, K).ok());
    const Eigen::Index n = queries.rows();
    const Eigen::Index d = queries.cols();
    const Eigen::VectorXd prior = priorDiagonal(gp, queries);
    const double calibration = gp.hssvdVarianceCalibrationFactorForTesting();
    ASSERT_GT(calibration, 0.0);
    ASSERT_EQ(gp.varianceConvention(), Convention::Predictive);

    Eigen::VectorXd predictive_e, latent_e;
    Eigen::MatrixXd predictive_g, latent_g;
    ASSERT_TRUE(gpr::posterior::posteriorVariances(gp, queries, {},
                                                   predictive_e, predictive_g)
                    .ok());
    gp.setVarianceConvention(Convention::Latent);
    ASSERT_TRUE(
        gpr::posterior::posteriorVariances(gp, queries, {}, latent_e, latent_g)
            .ok());
    const double noise =
        gp.outputScale() * gp.outputScale() * gp.likelihoodNoiseVariance();
    ASSERT_GT(noise, 0.0);
    for (Eigen::Index b = 0; b < n; ++b) {
        EXPECT_NEAR(latent_e(b) / calibration, K(b, b), 1e-9 * prior(b)) << b;
        EXPECT_NEAR(predictive_e(b) / calibration, K(b, b) + noise,
                    1e-9 * (prior(b) + noise))
            << b;
        for (Eigen::Index c = 0; c < d; ++c) {
            const Eigen::Index i = (1 + c) * n + b;
            EXPECT_NEAR(latent_g(b, c) / calibration, K(i, i), 1e-9 * prior(i))
                << b << " " << c;
            EXPECT_NEAR(predictive_g(b, c) / calibration, K(i, i) + noise,
                        1e-9 * (prior(i) + noise))
                << b << " " << c;
        }
    }

    // A calibration factor rescales the reported variance and leaves the
    // covariance alone.
    gp.setHssvdVarianceCalibrationFactorForTesting(3.0 * calibration);
    Eigen::MatrixXd recalibrated;
    ASSERT_TRUE(
        gpr::posterior::posteriorJointCovariance(gp, queries, {}, recalibrated)
            .ok());
    EXPECT_EQ(recalibrated, K);
    Eigen::VectorXd scaled_e;
    Eigen::MatrixXd scaled_g;
    ASSERT_TRUE(
        gpr::posterior::posteriorVariances(gp, queries, {}, scaled_e, scaled_g)
            .ok());
    for (Eigen::Index b = 0; b < n; ++b)
        EXPECT_DOUBLE_EQ(scaled_e(b), 3.0 * latent_e(b));
}

// A gradient channel is the derivative of the energy channel, so the energy
// block C at displaced points gives every other entry of the matrix,
//
//   cov(E_a, G_bc)  = d/dy_c C(x_a, y)       at y = x_b,
//   cov(G_ac, G_be) = d^2/dx_c dy_e C(x, y)  at x = x_a, y = x_b,
//
// and since the reported energy variance is V(x) = f (C(x, x) + noise) with
// the calibration factor f, its slope is dV/dx_c = 2 f cov(E_a, G_ac).
TEST_P(JointCovarianceBackends, GradientChannelsDifferentiateTheEnergyChannel)
{
    const Eigen::Index n = queries.rows();
    const Eigen::Index d = queries.cols();
    Eigen::MatrixXd K;
    ASSERT_TRUE(
        gpr::posterior::posteriorJointCovariance(gp, queries, {}, K).ok());
    const double calibration = gp.hssvdVarianceCalibrationFactorForTesting();
    Eigen::VectorXd own(n * d);
    for (Eigen::Index channel = 0; channel < n * d; ++channel)
        own(channel) = 2.0 * calibration * K(channel % n, n + channel);

    const char* names[] = {"energy and gradient", "gradient and gradient",
                           "slope of the variance"};
    std::vector<double> previous(3, std::numeric_limits<double>::infinity());
    for (const double h: {8e-3, 4e-3, 2e-3}) {
        SCOPED_TRACE("h " + std::to_string(h));
        // The points, then each of them moved by +h and by -h along each
        // coordinate, in the order of the gradient channels.
        Eigen::MatrixXd points(n + 2 * n * d, d);
        Eigen::MatrixXd difference =
            Eigen::MatrixXd::Zero(points.rows(), n * d);
        points.topRows(n) = queries;
        for (Eigen::Index channel = 0; channel < n * d; ++channel)
            for (const int side: {0, 1}) {
                const Eigen::Index row = n + 2 * channel + side;
                const double step = side == 0 ? h : -h;
                points.row(row) = queries.row(channel % n);
                points(row, channel / n) += step;
                difference(row, channel) = 0.5 / step;
            }
        Eigen::MatrixXd joint, slopes;
        Eigen::VectorXd variance;
        ASSERT_TRUE(
            gpr::posterior::posteriorJointCovariance(gp, points, {}, joint)
                .ok());
        ASSERT_TRUE(
            gpr::posterior::posteriorVariances(gp, points, {}, variance, slopes)
                .ok());
        const Eigen::MatrixXd energies =
            joint.topLeftCorner(points.rows(), points.rows());
        const Eigen::MatrixXd mixed = energies.topRows(n) * difference;
        const Eigen::MatrixXd curved =
            difference.transpose() * energies * difference;
        const Eigen::VectorXd slope = difference.transpose() * variance;
        const double error[] = {
            (mixed - K.topRightCorner(n, n * d)).norm() /
                K.topRightCorner(n, n * d).norm(),
            (curved - K.bottomRightCorner(n * d, n * d)).norm() /
                K.bottomRightCorner(n * d, n * d).norm(),
            (slope - own).norm() / own.norm()};
        // The error of a central difference shrinks fourfold with every
        // halving of the step.
        for (std::size_t i = 0; i < previous.size(); ++i) {
            EXPECT_LT(error[i], 1e-2) << names[i];
            EXPECT_LT(error[i], 0.3 * previous[i]) << names[i];
            previous[i] = error[i];
        }
    }
}

INSTANTIATE_TEST_SUITE_P(PosteriorDerivativesCore, JointCovarianceBackends,
                         ::testing::Values(false, true),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return std::string(info.param ? "Hssvd"
                                                           : "Cholesky");
                         });

TEST(PosteriorDerivativesCore, JointCovarianceSharesTheAdmission)
{
    gpr::GaussianProcessRegression gp;
    Eigen::MatrixXd queries;
    trainCalibratedBeads(gp, queries);
    const Eigen::MatrixXd sentinel = Eigen::MatrixXd::Constant(2, 2, 4.5);
    Eigen::MatrixXd K = sentinel;

    gpr::posterior::DerivativeOptions options;
    options.max_energy_std = 1e-300;
    const auto outside =
        gpr::posterior::posteriorJointCovariance(gp, queries, options, K);
    EXPECT_EQ(outside.status, gpr::posterior::DerivativeStatus::OutOfSupport);
    EXPECT_EQ(outside.n_points, 3);
    EXPECT_GT(outside.max_energy_std, 0.0);
    EXPECT_EQ(K, sentinel);

    const Eigen::MatrixXd narrow = queries.leftCols(17);
    EXPECT_EQ(
        gpr::posterior::posteriorJointCovariance(gp, narrow, {}, K).status,
        gpr::posterior::DerivativeStatus::InvalidArgument);
    Eigen::MatrixXd bad = queries;
    bad(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(gpr::posterior::posteriorJointCovariance(gp, bad, {}, K).status,
              gpr::posterior::DerivativeStatus::InvalidArgument);
    EXPECT_EQ(K, sentinel);

    // A materially negative reported variance is refused by the admission
    // before the covariance is formed.
    gp.setHssvdVarianceCalibrationFactorForTesting(-1.0);
    const auto refused =
        gpr::posterior::posteriorJointCovariance(gp, queries, {}, K);
    EXPECT_EQ(refused.status, gpr::posterior::DerivativeStatus::Unsupported)
        << refused.message;
    EXPECT_EQ(K, sentinel);
}

TEST(PosteriorDerivativesCore, RigidGeneratorsAreUnitAndSpanTheProjectorKernel)
{
    const auto rows = beadRows();
    ASSERT_FALSE(rows.empty());
    const Eigen::VectorXd x =
        Eigen::Map<const Eigen::VectorXd>(rows[0].data(), 18);
    const Eigen::MatrixXd t = gpr::posterior::rigidGenerators(x);
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(t.col(k).norm(), 1.0, 1e-15);
    const Eigen::MatrixXd P = gpr::posterior::rigidProjector(x);
    EXPECT_LT((P * t).norm(), 1e-13);
    EXPECT_LT((P * P - P).norm(), 1e-13);
    EXPECT_NEAR(P.trace(), 12.0, 1e-12);

    // A linear molecule loses the rotation about its axis.
    Eigen::VectorXd line(6);
    line << 0, 0, 0, 0, 0, 1.4;
    const Eigen::MatrixXd tl = gpr::posterior::rigidGenerators(line);
    EXPECT_EQ(tl.col(5).norm(), 0.0);
    EXPECT_NEAR(gpr::posterior::rigidProjector(line).trace(), 1.0, 1e-12);
}

}  // namespace
