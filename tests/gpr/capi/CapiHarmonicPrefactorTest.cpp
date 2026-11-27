// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Harmonic (Vineyard) rate prefactors of the C API (Section 6d). Each
// refined half is compared with the full central-difference Hessian of the
// same oracle (GPR_HTST_MEASURED, 2 n_coords calls) at the same point, on
// Muller-Brown and a symmetric Eckart barrier written in the three
// distances of a triatomic, the Lennard-Jones heptamer from gpr_minimize,
// the H + CH4 bead geometries of bench/instanton_gp/data and a GP NEB on
// the Muller-Brown triatomic. Oracle call counts are pinned exactly.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "gpr/capi/gpr_optim_c.h"
#include "gpr/optimization/HarmonicPrefactor.h"
#include "gpr/optimization/StencilIndex.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "rgpot/Potential.hpp"

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

// ---------------------------------------------------------------- surfaces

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

/// Muller-Brown in units of 100: a barrier of order one, so the NEB's
/// default springs keep the band on the path.
void mullerBrownScaledInternal(const double* q, double& e, double* g)
{
    mullerBrownInternal(q, e, g);
    e *= 1e-2;
    for (int i = 0; i < 3; ++i)
        g[i] *= 1e-2;
}

constexpr double kEckartV0 = 1.0, kEckartA = 0.3, kEckartK = 4.0;

void eckartInternal(const double* q, double& e, double* g)
{
    const double s = 1.0 / std::cosh(q[0] / kEckartA);
    e = kEckartV0 * s * s + 0.5 * kEckartK * (q[1] * q[1] + q[2] * q[2]);
    g[0] = -2.0 * kEckartV0 * s * s * std::tanh(q[0] / kEckartA) / kEckartA;
    g[1] = kEckartK * q[1];
    g[2] = kEckartK * q[2];
}

/// q = (r01, r02, r12) - offset.
constexpr double kMbOffset[3] = {2.0, 1.0, 2.5};
constexpr double kEckartOffset[3] = {2.0, 2.0, 2.0};
constexpr int kPairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};

// Stationary points of Muller-Brown (minimum A and the saddle next to it).
constexpr double kMbMinimum[3] = {-0.558223634633024, 1.441725841804669, 0.0};
constexpr double kMbSaddle[3] = {-0.822001558732732, 0.624312802814871, 0.0};

struct Triatomic {
    InternalSurface surface;
    const double* offset;
};

/// Rows d r_p / d x of the three distances at x.
Eigen::Matrix<double, 3, 9> distanceJacobian(const double* x)
{
    Eigen::Matrix<double, 3, 9> J = Eigen::Matrix<double, 3, 9>::Zero();
    for (int p = 0; p < 3; ++p) {
        const Eigen::Vector3d d =
            Eigen::Map<const Eigen::Vector3d>(x + 3 * kPairs[p][1]) -
            Eigen::Map<const Eigen::Vector3d>(x + 3 * kPairs[p][0]);
        const Eigen::Vector3d u = d / d.norm();
        J.block<1, 3>(p, 3 * kPairs[p][1]) = u.transpose();
        J.block<1, 3>(p, 3 * kPairs[p][0]) = -u.transpose();
    }
    return J;
}

void triatomicEnergy(const Triatomic& t, const double* x, double& e, double* g)
{
    double q[3];
    for (int p = 0; p < 3; ++p) {
        const Eigen::Vector3d d =
            Eigen::Map<const Eigen::Vector3d>(x + 3 * kPairs[p][1]) -
            Eigen::Map<const Eigen::Vector3d>(x + 3 * kPairs[p][0]);
        q[p] = d.norm() - t.offset[p];
    }
    double gq[3];
    t.surface(q, e, gq);
    const Eigen::Matrix<double, 3, 9> J = distanceJacobian(x);
    Eigen::Map<Eigen::Matrix<double, 9, 1>> gradient(g);
    gradient = J.transpose() * Eigen::Map<const Eigen::Vector3d>(gq);
}

/// A planar triatomic with internal coordinates q, turned by a fixed
/// rotation so no Cartesian axis is special.
std::vector<double> triatomic(const double* offset, const double* q)
{
    const double r01 = q[0] + offset[0], r02 = q[1] + offset[1],
                 r12 = q[2] + offset[2];
    const double c = (r01 * r01 + r02 * r02 - r12 * r12) / (2.0 * r01 * r02);
    const Eigen::Vector3d atoms[3] = {
        Eigen::Vector3d(0.1, -0.2, 0.3), Eigen::Vector3d(0.1 + r01, -0.2, 0.3),
        Eigen::Vector3d(0.1 + r02 * c, -0.2 + r02 * std::sqrt(1.0 - c * c),
                        0.3)};
    const Eigen::Matrix3d turn =
        Eigen::AngleAxisd(0.4, Eigen::Vector3d(1.0, 2.0, 2.0).normalized())
            .toRotationMatrix();
    std::vector<double> x(9);
    for (int a = 0; a < 3; ++a)
        Eigen::Map<Eigen::Vector3d>(x.data() + 3 * a) = turn * atoms[a];
    return x;
}

constexpr double kLjEpsilon = 1.0, kLjSigma = 1.0;
constexpr double kBeadEpsilon = 0.05, kBeadSigma = 1.8;

// ---------------------------------------------------------------- oracles

struct Counted {
    const Triatomic* triatomic = nullptr;
    int lj_atoms = 0;
    double epsilon = 0.0, sigma = 0.0;
    int calls = 0;
};

void countedOracle(int n, const double* x, double* e, double* g, void* data)
{
    auto* state = static_cast<Counted*>(data);
    ++state->calls;
    if (state->triatomic != nullptr) {
        ASSERT_EQ(n, 9);
        triatomicEnergy(*state->triatomic, x, *e, g);
        return;
    }
    ASSERT_EQ(n, 3 * state->lj_atoms);
    ASSERT_EQ(gpr_potential_lj(x, state->lj_atoms, state->epsilon, state->sigma,
                               e, g),
              GPR_SUCCESS);
}

void countedForce(long n_atoms, const double* x, const int*, double* force,
                  double* energy, double*, const double*, void* data)
{
    std::vector<double> gradient(3 * n_atoms);
    countedOracle(3 * n_atoms, x, energy, gradient.data(), data);
    for (long i = 0; i < 3 * n_atoms; ++i)
        force[i] = -gradient[i];
}

// ---------------------------------------------------------------- models

struct Model {
    gpr_atoms_t atoms = nullptr;
    gpr_model_t model = nullptr;
    Model() = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model()
    {
        gpr_model_destroy(model);
        gpr_atoms_destroy(atoms);
    }
};

void train(Model& m, int n_atoms, Counted& oracle,
           const std::vector<std::vector<double>>& points)
{
    const int d = 3 * n_atoms;
    std::vector<double> R, E, G(points.size() * d);
    for (std::size_t i = 0; i < points.size(); ++i) {
        double e = 0.0;
        countedOracle(d, points[i].data(), &e, G.data() + i * d, &oracle);
        R.insert(R.end(), points[i].begin(), points[i].end());
        E.push_back(e);
    }
    oracle.calls = 0;
    m.atoms = gpr_atoms_create_simple(n_atoms);
    ASSERT_NE(m.atoms, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 60;
    m.model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_EQ(gpr_model_init(m.model, &config, m.atoms), GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(gpr_model_train(m.model, R.data(), E.data(), G.data(),
                              static_cast<int>(E.size()), d),
              GPR_SUCCESS)
        << gpr_last_error();
}

/// A 3 x 3 x 3 grid of internal coordinates around q0.
std::vector<std::vector<double>> triatomicGrid(const double* offset,
                                               const double* q0, double h)
{
    std::vector<std::vector<double>> points;
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k) {
                const double q[3] = {q0[0] + h * i, q0[1] + h * j,
                                     q0[2] + h * k};
                points.push_back(triatomic(offset, q));
            }
    return points;
}

gpr_htst_half_t freshHalf()
{
    gpr_htst_half_t half;
    std::memset(&half, 0, sizeof half);
    half.struct_size = sizeof half;
    return half;
}

gpr_htst_options_t withMode(int mode)
{
    gpr_htst_options_t options = gpr_htst_options_defaults();
    options.mode = mode;
    return options;
}

struct Pair {
    gpr_htst_half_t refined = freshHalf();
    gpr_htst_half_t measured = freshHalf();
    int refined_calls = 0;
    int measured_calls = 0;
};

/// A refined and a measured half at x with the same oracle.
Pair refinedAndMeasured(gpr_model_t model, Counted& oracle,
                        const std::vector<double>& x, int kind,
                        const double* masses = nullptr, int n_masses = 0,
                        const gpr_htst_options_t* base = nullptr)
{
    Pair out;
    const int d = static_cast<int>(x.size());
    gpr_htst_options_t options = base ? *base : withMode(GPR_HTST_REFINED);
    options.mode = GPR_HTST_REFINED;
    oracle.calls = 0;
    EXPECT_EQ(
        gpr_htst_half(model, countedOracle, &oracle, &options, masses, n_masses,
                      x.data(), d, kind, nullptr, nullptr, &out.refined),
        GPR_SUCCESS)
        << gpr_last_error();
    out.refined_calls = oracle.calls;
    options.mode = GPR_HTST_MEASURED;
    oracle.calls = 0;
    EXPECT_EQ(gpr_htst_half(nullptr, countedOracle, &oracle, &options, masses,
                            n_masses, x.data(), d, kind, nullptr, nullptr,
                            &out.measured),
              GPR_SUCCESS)
        << gpr_last_error();
    out.measured_calls = oracle.calls;
    return out;
}

void printRow(const char* name, const Pair& p)
{
    std::printf(
        "[htst] %-22s refined %.6f (%d calls, %d measured, std "
        "%.2e) measured %.6f (%d calls) |diff| %.2e\n",
        name, p.refined.ln_sum, p.refined_calls, p.refined.n_measured,
        p.refined.ln_sum_std, p.measured.ln_sum, p.measured_calls,
        std::abs(p.refined.ln_sum - p.measured.ln_sum));
}

// ------------------------------------------------- analytic Hessian halves

TEST(CapiHarmonicPrefactor, DiatomicStretchIsTheOnlyVibration)
{
    // E = k/2 (r - r0)^2 along x: one mode, omega^2 = k / mu.
    const double k = 3.0, m1 = 1.0, m2 = 4.0, mu = m1 * m2 / (m1 + m2);
    const double x[6] = {0.0, 0.0, 0.0, 1.5, 0.0, 0.0};
    double H[36] = {};
    H[0] = k;
    H[3] = -k;
    H[18] = -k;
    H[21] = k;
    const double masses[2] = {m1, m2};
    double frequencies[6];
    gpr_htst_half_t half = freshHalf();
    ASSERT_EQ(gpr_htst_half_from_hessian(nullptr, masses, 2, H, x, 6,
                                         GPR_HTST_MINIMUM, frequencies, &half),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(half.status, GPR_HTST_OK);
    EXPECT_EQ(half.source, GPR_HTST_SOURCE_MEASURED);
    EXPECT_EQ(half.n_projected, 5);
    EXPECT_EQ(half.n_modes, 1);
    EXPECT_EQ(half.n_negative, 0);
    EXPECT_EQ(half.oracle_calls, 0);
    EXPECT_EQ(half.converged, 1);
    EXPECT_EQ(half.ln_sum_std, 0.0);
    const double nu = std::sqrt(k / mu) / kTwoPi;
    EXPECT_NEAR(half.ln_sum, std::log(nu), 1e-12);
    EXPECT_NEAR(frequencies[0], nu, 1e-12 * nu);
    for (int i = 1; i < 6; ++i)
        EXPECT_EQ(frequencies[i], 0.0);

    // omega_scale multiplies every frequency.
    gpr_htst_options_t options = gpr_htst_options_defaults();
    options.omega_scale = GPR_HTST_OMEGA_EV_ANGSTROM_AMU;
    gpr_htst_half_t scaled = freshHalf();
    ASSERT_EQ(gpr_htst_half_from_hessian(&options, masses, 2, H, x, 6,
                                         GPR_HTST_MINIMUM, nullptr, &scaled),
              GPR_SUCCESS);
    EXPECT_NEAR(scaled.ln_sum,
                half.ln_sum + std::log(GPR_HTST_OMEGA_EV_ANGSTROM_AMU), 1e-12);
}

TEST(CapiHarmonicPrefactor, SaddleIndexAndVineyardRatio)
{
    // One unit-mass atom, no projection: eigenvalues -2, 3, 5.
    gpr_htst_options_t options = gpr_htst_options_defaults();
    options.project_translation = 0;
    options.project_rotation = 0;
    const double x[3] = {0.2, -0.1, 0.4};
    const double saddle_h[9] = {-2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 5.0};
    const double minimum_h[9] = {1.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 5.0};
    double frequencies[3];
    gpr_htst_half_t saddle = freshHalf(), minimum = freshHalf();
    ASSERT_EQ(gpr_htst_half_from_hessian(&options, nullptr, 0, saddle_h, x, 3,
                                         GPR_HTST_SADDLE, frequencies, &saddle),
              GPR_SUCCESS);
    EXPECT_EQ(saddle.status, GPR_HTST_OK);
    EXPECT_EQ(saddle.n_negative, 1);
    EXPECT_EQ(saddle.n_modes, 2);
    EXPECT_NEAR(saddle.imaginary_frequency, std::sqrt(2.0) / kTwoPi, 1e-15);
    EXPECT_NEAR(frequencies[0], -std::sqrt(2.0) / kTwoPi, 1e-15);
    EXPECT_NEAR(
        saddle.ln_sum,
        std::log(std::sqrt(3.0) / kTwoPi) + std::log(std::sqrt(5.0) / kTwoPi),
        1e-14);
    ASSERT_EQ(gpr_htst_half_from_hessian(&options, nullptr, 0, minimum_h, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &minimum),
              GPR_SUCCESS);
    double ln_nu = 0.0, ln_nu_std = -1.0;
    ASSERT_EQ(gpr_htst_ln_prefactor(&minimum, &saddle, &ln_nu, &ln_nu_std),
              GPR_SUCCESS);
    // nu = prod nu_min / prod' nu_saddle = nu(1) here.
    EXPECT_NEAR(ln_nu, std::log(1.0 / kTwoPi), 1e-14);
    EXPECT_EQ(ln_nu_std, 0.0);
    EXPECT_EQ(gpr_htst_ln_prefactor(&saddle, &minimum, &ln_nu, &ln_nu_std),
              GPR_ERR_INVALID_ARG);

    // The Vineyard ratio needs one more real mode at the minimum than at
    // the saddle. Equal counts and a gap of two are refused.
    gpr_htst_half_t same_count = minimum;
    same_count.n_modes = saddle.n_modes;
    EXPECT_EQ(gpr_htst_ln_prefactor(&same_count, &saddle, &ln_nu, &ln_nu_std),
              GPR_ERR_INVALID_ARG);
    gpr_htst_half_t two_extra = minimum;
    two_extra.n_modes = saddle.n_modes + 2;
    EXPECT_EQ(gpr_htst_ln_prefactor(&two_extra, &saddle, &ln_nu, &ln_nu_std),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_htst_ln_prefactor(&minimum, &saddle, &ln_nu, &ln_nu_std),
              GPR_SUCCESS);

    // The same Hessian named a minimum has the wrong index, never NaN.
    gpr_htst_half_t wrong = freshHalf();
    ASSERT_EQ(gpr_htst_half_from_hessian(&options, nullptr, 0, saddle_h, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &wrong),
              GPR_SUCCESS);
    EXPECT_EQ(wrong.status, GPR_HTST_WRONG_INDEX);
    EXPECT_TRUE(std::isfinite(wrong.ln_sum));
    EXPECT_EQ(gpr_htst_ln_prefactor(&wrong, &saddle, &ln_nu, &ln_nu_std),
              GPR_ERR_INVALID_ARG);
}

TEST(CapiHarmonicPrefactor, LnPrefactorRefusesHalvesOfDifferentOmegaScale)
{
    // The pair of SaddleIndexAndVineyardRatio, the minimum in rad/s for eV,
    // Angstrom and amu and the saddle in native units.
    gpr_htst_options_t native = gpr_htst_options_defaults();
    native.project_translation = 0;
    native.project_rotation = 0;
    gpr_htst_options_t scaled = native;
    scaled.omega_scale = GPR_HTST_OMEGA_EV_ANGSTROM_AMU;
    const double x[3] = {0.2, -0.1, 0.4};
    const double saddle_h[9] = {-2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 5.0};
    const double minimum_h[9] = {1.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 5.0};
    gpr_htst_half_t minimum = freshHalf(), saddle = freshHalf();
    ASSERT_EQ(gpr_htst_half_from_hessian(&scaled, nullptr, 0, minimum_h, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &minimum),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_htst_half_from_hessian(&native, nullptr, 0, saddle_h, x, 3,
                                         GPR_HTST_SADDLE, nullptr, &saddle),
              GPR_SUCCESS);
    ASSERT_EQ(minimum.status, GPR_HTST_OK);
    ASSERT_EQ(saddle.status, GPR_HTST_OK);
    EXPECT_EQ(minimum.omega_scale, GPR_HTST_OMEGA_EV_ANGSTROM_AMU);
    EXPECT_EQ(saddle.omega_scale, 1.0);

    double ln_nu = 7.0, ln_nu_std = 7.0;
    EXPECT_EQ(gpr_htst_ln_prefactor(&minimum, &saddle, &ln_nu, &ln_nu_std),
              GPR_ERR_UNIT_MISMATCH);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_UNIT_MISMATCH);
    EXPECT_NE(std::string(gpr_last_error()).find("omega_scale"),
              std::string::npos);
    EXPECT_STREQ(gpr_status_name(GPR_ERR_UNIT_MISMATCH),
                 "GPR_ERR_UNIT_MISMATCH");
    EXPECT_EQ(ln_nu, 7.0);
    EXPECT_EQ(ln_nu_std, 7.0);
    EXPECT_EQ(gpr_htst_ln_prefactor(&saddle, &minimum, &ln_nu, &ln_nu_std),
              GPR_ERR_INVALID_ARG);

    // Both halves in rad/s: one more factor of omega_scale at the minimum.
    gpr_htst_half_t native_minimum = freshHalf();
    ASSERT_EQ(
        gpr_htst_half_from_hessian(&native, nullptr, 0, minimum_h, x, 3,
                                   GPR_HTST_MINIMUM, nullptr, &native_minimum),
        GPR_SUCCESS);
    double native_ln_nu = 0.0;
    ASSERT_EQ(
        gpr_htst_ln_prefactor(&native_minimum, &saddle, &native_ln_nu, nullptr),
        GPR_SUCCESS);
    gpr_htst_half_t scaled_saddle = freshHalf();
    ASSERT_EQ(
        gpr_htst_half_from_hessian(&scaled, nullptr, 0, saddle_h, x, 3,
                                   GPR_HTST_SADDLE, nullptr, &scaled_saddle),
        GPR_SUCCESS);
    ASSERT_EQ(gpr_htst_ln_prefactor(&minimum, &scaled_saddle, &ln_nu, nullptr),
              GPR_SUCCESS);
    EXPECT_NEAR(ln_nu, native_ln_nu + std::log(GPR_HTST_OMEGA_EV_ANGSTROM_AMU),
                1e-12);

    // A half without a usable omega_scale is not a half to combine.
    gpr_htst_half_t short_half = minimum;
    short_half.struct_size = offsetof(gpr_htst_half_t, omega_scale);
    EXPECT_EQ(
        gpr_htst_ln_prefactor(&short_half, &scaled_saddle, &ln_nu, nullptr),
        GPR_ERR_INVALID_ARG);
    gpr_htst_half_t unset = minimum;
    unset.omega_scale = 0.0;
    EXPECT_EQ(gpr_htst_ln_prefactor(&unset, &scaled_saddle, &ln_nu, nullptr),
              GPR_ERR_INVALID_ARG);
}

TEST(CapiHarmonicPrefactor, LnPrefactorRefusesForeignOrNonFiniteHalves)
{
    // gpr_htst_half_t is caller-owned and can arrive from a stored result,
    // another system or another build, so ln_prefactor checks what it adds.
    gpr_htst_options_t options = gpr_htst_options_defaults();
    options.project_translation = 0;
    options.project_rotation = 0;
    const double x[3] = {0.2, -0.1, 0.4};
    const double saddle_h[9] = {-2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 5.0};
    const double minimum_h[9] = {1.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 5.0};
    gpr_htst_half_t minimum = freshHalf(), saddle = freshHalf();
    ASSERT_EQ(gpr_htst_half_from_hessian(&options, nullptr, 0, minimum_h, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &minimum),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_htst_half_from_hessian(&options, nullptr, 0, saddle_h, x, 3,
                                         GPR_HTST_SADDLE, nullptr, &saddle),
              GPR_SUCCESS);
    const auto refused = [](const gpr_htst_half_t& min,
                            const gpr_htst_half_t& sad) {
        double ln_nu = 7.0, ln_nu_std = 7.0;
        const int status =
            gpr_htst_ln_prefactor(&min, &sad, &ln_nu, &ln_nu_std);
        return status == GPR_ERR_INVALID_ARG &&
               gpr_last_status() == GPR_ERR_INVALID_ARG && ln_nu == 7.0 &&
               ln_nu_std == 7.0;
    };

    gpr_htst_half_t other_system = saddle;
    other_system.n_coords = 6;
    EXPECT_TRUE(refused(minimum, other_system));
    EXPECT_NE(std::string(gpr_last_error()).find("n_coords"),
              std::string::npos);

    for (const double bad: {std::numeric_limits<double>::infinity(),
                            -std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN()}) {
        gpr_htst_half_t bad_sum = minimum;
        bad_sum.ln_sum = bad;
        EXPECT_TRUE(refused(bad_sum, saddle)) << bad;
        gpr_htst_half_t bad_std = saddle;
        bad_std.ln_sum_std = bad;
        EXPECT_TRUE(refused(minimum, bad_std)) << bad;
    }
    gpr_htst_half_t negative_std = minimum;
    negative_std.ln_sum_std = -0.5;
    EXPECT_TRUE(refused(negative_std, saddle));

    // Finite sums whose difference or spread overflows.
    gpr_htst_half_t high = minimum, low = saddle;
    high.ln_sum = 1e308;
    low.ln_sum = -1e308;
    EXPECT_TRUE(refused(high, low));
    EXPECT_NE(std::string(gpr_last_error()).find("overflows"),
              std::string::npos);
    high = minimum;
    low = saddle;
    high.ln_sum_std = 1.5e308;
    low.ln_sum_std = 1.5e308;
    EXPECT_TRUE(refused(high, low));

    double ln_nu = 0.0;
    EXPECT_EQ(gpr_htst_ln_prefactor(&minimum, &saddle, &ln_nu, nullptr),
              GPR_SUCCESS);
    EXPECT_NEAR(ln_nu, std::log(1.0 / kTwoPi), 1e-14);
}

/// The half of diag(lambda) at one unit-mass atom with no projection.
gpr_htst_half_t diagonalHalf(const double (&lambda)[3], double omega_scale,
                             int kind, double* frequencies = nullptr)
{
    gpr_htst_options_t options = gpr_htst_options_defaults();
    options.project_translation = 0;
    options.project_rotation = 0;
    options.omega_scale = omega_scale;
    const double x[3] = {0.2, -0.1, 0.4};
    double H[9] = {};
    for (int i = 0; i < 3; ++i)
        H[4 * i] = lambda[i];
    gpr_htst_half_t half = freshHalf();
    EXPECT_EQ(gpr_htst_half_from_hessian(&options, nullptr, 0, H, x, 3, kind,
                                         frequencies, &half),
              GPR_SUCCESS)
        << gpr_last_error();
    return half;
}

TEST(CapiHarmonicPrefactor, ExtremeButRepresentableSpectraStayExact)
{
    // ln nu_i = ln(lambda_i) / 2 - ln(2 pi) + ln(omega_scale): no square
    // root or product of scales is formed before the log.
    const double huge[3] = {1e300, 2e300, 4e300};
    double frequencies[3];
    const gpr_htst_half_t big =
        diagonalHalf(huge, 1e-200, GPR_HTST_MINIMUM, frequencies);
    ASSERT_EQ(big.status, GPR_HTST_OK);
    double expected = 0.0;
    for (const double value: huge)
        expected += 0.5 * std::log(value) - std::log(kTwoPi) + std::log(1e-200);
    EXPECT_NEAR(big.ln_sum, expected, 1e-12 * std::abs(expected));
    EXPECT_NEAR(frequencies[0], 1e-50 / kTwoPi, 1e-13 * 1e-50 / kTwoPi);

    const double tiny[3] = {1e-300, 2e-300, 4e-300};
    const gpr_htst_half_t small =
        diagonalHalf(tiny, 1e200, GPR_HTST_MINIMUM, frequencies);
    ASSERT_EQ(small.status, GPR_HTST_OK);
    expected = 0.0;
    for (const double value: tiny)
        expected += 0.5 * std::log(value) - std::log(kTwoPi) + std::log(1e200);
    EXPECT_NEAR(small.ln_sum, expected, 1e-12 * std::abs(expected));
    EXPECT_NEAR(frequencies[0], 1e50 / kTwoPi, 1e-13 * 1e50 / kTwoPi);
}

TEST(CapiHarmonicPrefactor, OverflowingFrequencyIsUnavailableNotInfinite)
{
    // sqrt(1e300) 1e200 / (2 pi) is past DBL_MAX.
    const double huge[3] = {1e300, 2e300, 4e300};
    const gpr_htst_half_t minimum = diagonalHalf(huge, 1e200, GPR_HTST_MINIMUM);
    EXPECT_EQ(minimum.status, GPR_HTST_UNAVAILABLE);
    EXPECT_TRUE(std::isfinite(minimum.ln_sum));
    EXPECT_EQ(minimum.n_modes, 0);

    // The unstable mode alone overflows: imaginary_frequency has no value.
    const double saddle_h[3] = {-1e300, 1e296, 2e296};
    const gpr_htst_half_t saddle =
        diagonalHalf(saddle_h, 1e160, GPR_HTST_SADDLE);
    EXPECT_EQ(saddle.status, GPR_HTST_UNAVAILABLE);
    EXPECT_TRUE(std::isfinite(saddle.imaginary_frequency));

    // A scale near DBL_MAX overflows an ordinary curvature.
    const double plain[3] = {1e10, 2e10, 4e10};
    EXPECT_EQ(diagonalHalf(plain, 1e308, GPR_HTST_MINIMUM).status,
              GPR_HTST_UNAVAILABLE);
}

TEST(CapiHarmonicPrefactor, UnavailableHalfLeavesItsReasonInLastError)
{
    // The C half has no message field. A direct call that writes an
    // unavailable half succeeds and names the reason, as the search reads do.
    const double huge[3] = {1e300, 2e300, 4e300};
    const gpr_htst_half_t overflow =
        diagonalHalf(huge, 1e200, GPR_HTST_MINIMUM);
    ASSERT_EQ(overflow.status, GPR_HTST_UNAVAILABLE);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
    EXPECT_NE(std::string(gpr_last_error()).find("overflows"),
              std::string::npos)
        << gpr_last_error();

    // One atom with translations and rotations projected has no modes left.
    gpr_htst_options_t projected = gpr_htst_options_defaults();
    const double x[3] = {0.2, -0.1, 0.4};
    const double H[9] = {1.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 5.0};
    gpr_htst_half_t none = freshHalf();
    ASSERT_EQ(gpr_htst_half_from_hessian(&projected, nullptr, 0, H, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &none),
              GPR_SUCCESS);
    ASSERT_EQ(none.status, GPR_HTST_UNAVAILABLE);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
    EXPECT_NE(std::string(gpr_last_error()).find("no vibrational modes"),
              std::string::npos)
        << gpr_last_error();

    const double plain[3] = {1.0, 3.0, 5.0};
    ASSERT_EQ(diagonalHalf(plain, 1.0, GPR_HTST_MINIMUM).status, GPR_HTST_OK);
    EXPECT_STREQ(gpr_last_error(), "");
}

TEST(CapiHarmonicPrefactor, UnderflowingFrequencyIsUnavailableNotZero)
{
    // sqrt(1e-300) 1e-300 / (2 pi) is below the smallest subnormal.
    const double tiny[3] = {1e-300, 2e-300, 4e-300};
    const gpr_htst_half_t minimum =
        diagonalHalf(tiny, 1e-300, GPR_HTST_MINIMUM);
    EXPECT_EQ(minimum.status, GPR_HTST_UNAVAILABLE);
    EXPECT_TRUE(std::isfinite(minimum.ln_sum));

    // 1e-150 1e-160 is subnormal: a frequency with few significant bits.
    EXPECT_EQ(diagonalHalf(tiny, 1e-160, GPR_HTST_MINIMUM).status,
              GPR_HTST_UNAVAILABLE);
}

TEST(CapiHarmonicPrefactor, SubnormalEigenvaluesAreUnavailable)
{
    // Every eigenvalue subnormal: the spectrum has lost its significant
    // bits, and the near-zero cutoff underflows to zero with it.
    const double denormal[3] = {3e-320, 5e-320, 7e-320};
    const gpr_htst_half_t minimum =
        diagonalHalf(denormal, 1.0, GPR_HTST_MINIMUM);
    EXPECT_EQ(minimum.status, GPR_HTST_UNAVAILABLE);
    EXPECT_EQ(minimum.n_modes, 0);

    const double saddle_h[3] = {-5e-320, 3e-320, 7e-320};
    EXPECT_EQ(diagonalHalf(saddle_h, 1.0, GPR_HTST_SADDLE).status,
              GPR_HTST_UNAVAILABLE);
}

TEST(CapiHarmonicPrefactor, SubnormalScalesAndMassesAreInvalid)
{
    const double x[3] = {0.2, -0.1, 0.4};
    const double H[9] = {1.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 5.0};
    gpr_htst_options_t options = gpr_htst_options_defaults();
    options.project_translation = 0;
    options.project_rotation = 0;
    options.omega_scale = 1e-310;
    gpr_htst_half_t half = freshHalf();
    EXPECT_EQ(gpr_htst_half_from_hessian(&options, nullptr, 0, H, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &half),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_request_prefactor(&options, nullptr, 0), GPR_ERR_INVALID_ARG);

    options.omega_scale = 1.0;
    const double denormal_mass = 1e-310;
    EXPECT_EQ(gpr_htst_half_from_hessian(&options, &denormal_mass, 1, H, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &half),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_request_prefactor(&options, &denormal_mass, 1),
              GPR_ERR_INVALID_ARG);
}

TEST(CapiHarmonicPrefactor, OverflowingMassWeightingIsUnavailable)
{
    // 1e300 / 1e-10 is past DBL_MAX before any eigenvalue exists.
    const double x[3] = {0.2, -0.1, 0.4};
    const double H[9] = {1e300, 0.0, 0.0, 0.0, 2e300, 0.0, 0.0, 0.0, 4e300};
    gpr_htst_options_t options = gpr_htst_options_defaults();
    options.project_translation = 0;
    options.project_rotation = 0;
    const double mass = 1e-10;
    gpr_htst_half_t half = freshHalf();
    ASSERT_EQ(gpr_htst_half_from_hessian(&options, &mass, 1, H, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &half),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(half.status, GPR_HTST_UNAVAILABLE);
    EXPECT_TRUE(std::isfinite(half.ln_sum));
}

TEST(CapiHarmonicPrefactor, ArgumentsAndStructSizes)
{
    const double x[3] = {0.0, 0.0, 0.0};
    const double H[9] = {1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0};
    gpr_htst_options_t options = gpr_htst_options_defaults();
    EXPECT_EQ(options.struct_size, sizeof options);
    EXPECT_EQ(options.enabled, 1);
    EXPECT_EQ(options.mode, GPR_HTST_REFINED);
    EXPECT_EQ(options.project_translation, 1);
    EXPECT_EQ(options.project_rotation, 1);
    EXPECT_EQ(options.max_measured, 0);
    EXPECT_EQ(options.omega_scale, 1.0);
    EXPECT_EQ(options.tolerance, 1e-3);
    EXPECT_EQ(options.fd_step, 1e-3);
    EXPECT_EQ(options.variance_step, 0.0);
    gpr_htst_half_t half = freshHalf();

    // One atom: every rigid mode projected leaves nothing to sum.
    ASSERT_EQ(gpr_htst_half_from_hessian(nullptr, nullptr, 0, H, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &half),
              GPR_SUCCESS);
    EXPECT_EQ(half.status, GPR_HTST_UNAVAILABLE);
    EXPECT_EQ(half.n_modes, 0);

    options.struct_size = offsetof(gpr_htst_options_t, project_translation);
    options.project_translation = 0;
    ASSERT_EQ(gpr_htst_half_from_hessian(&options, nullptr, 0, H, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &half),
              GPR_SUCCESS);
    EXPECT_EQ(half.status, GPR_HTST_UNAVAILABLE)
        << "a field past struct_size keeps its default";

    options = gpr_htst_options_defaults();
    options.tolerance = 0.0;
    EXPECT_EQ(gpr_htst_half_from_hessian(&options, nullptr, 0, H, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &half),
              GPR_ERR_INVALID_ARG);
    options = gpr_htst_options_defaults();
    options.mode = 7;
    EXPECT_EQ(gpr_htst_half_from_hessian(&options, nullptr, 0, H, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &half),
              GPR_ERR_INVALID_ARG);
    options.struct_size = 0;
    EXPECT_EQ(gpr_htst_half_from_hessian(&options, nullptr, 0, H, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &half),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_htst_half_from_hessian(nullptr, nullptr, 0, H, x, 3, 5,
                                         nullptr, &half),
              GPR_ERR_INVALID_ARG);
    const double mass = -1.0;
    EXPECT_EQ(gpr_htst_half_from_hessian(nullptr, &mass, 1, H, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &half),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_htst_half_from_hessian(nullptr, nullptr, 2, H, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &half),
              GPR_ERR_INVALID_ARG);
    double bad[9];
    std::memcpy(bad, H, sizeof bad);
    bad[4] = std::nan("");
    EXPECT_EQ(gpr_htst_half_from_hessian(nullptr, nullptr, 0, bad, x, 3,
                                         GPR_HTST_MINIMUM, nullptr, &half),
              GPR_ERR_INVALID_ARG);

    // A short half is written up to its size.
    gpr_htst_half_t short_half;
    std::memset(&short_half, 0x5a, sizeof short_half);
    short_half.struct_size = offsetof(gpr_htst_half_t, ln_sum);
    options = gpr_htst_options_defaults();
    options.project_translation = 0;
    options.project_rotation = 0;
    ASSERT_EQ(
        gpr_htst_half_from_hessian(&options, nullptr, 0, H, x, 3,
                                   GPR_HTST_MINIMUM, nullptr, &short_half),
        GPR_SUCCESS);
    EXPECT_EQ(short_half.n_modes, 3);
    gpr_htst_half_t untouched;
    std::memset(&untouched, 0x5a, sizeof untouched);
    EXPECT_EQ(
        std::memcmp(&short_half.ln_sum, &untouched.ln_sum, sizeof(double)), 0);
    short_half.struct_size = 0;
    EXPECT_EQ(
        gpr_htst_half_from_hessian(&options, nullptr, 0, H, x, 3,
                                   GPR_HTST_MINIMUM, nullptr, &short_half),
        GPR_ERR_INVALID_ARG);

    // Checked extents.
    double frequencies[3];
    EXPECT_EQ(gpr_htst_half_from_hessian_checked(&options, nullptr, 0, 0, H, 8,
                                                 x, 3, 3, GPR_HTST_MINIMUM,
                                                 frequencies, 3, &half),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_htst_half_from_hessian_checked(&options, nullptr, 0, 0, H, 9,
                                                 x, 3, 3, GPR_HTST_MINIMUM,
                                                 frequencies, 2, &half),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_htst_half_from_hessian_checked(&options, nullptr, 0, 0, H, 9,
                                                 x, 3, 3, GPR_HTST_MINIMUM,
                                                 frequencies, 3, &half),
              GPR_SUCCESS);

    // A null model is a null handle, before the oracle requirement.
    EXPECT_EQ(gpr_htst_half(nullptr, nullptr, nullptr, nullptr, nullptr, 0, x,
                            3, GPR_HTST_MINIMUM, nullptr, nullptr, &half),
              GPR_ERR_NULL_HANDLE);
    gpr_htst_options_t surrogate = withMode(GPR_HTST_SURROGATE);
    EXPECT_EQ(gpr_htst_half(nullptr, nullptr, nullptr, &surrogate, nullptr, 0,
                            x, 3, GPR_HTST_MINIMUM, nullptr, nullptr, &half),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_search_prefactor(7, &half, nullptr, nullptr, 0),
              GPR_ERR_INVALID_ARG);
}

// ------------------------------------------------- refined vs measured

TEST(CapiHarmonicPrefactor, EckartSaddleMatchesTheAnalyticHessian)
{
    const Triatomic eckart{eckartInternal, kEckartOffset};
    Counted oracle;
    oracle.triatomic = &eckart;
    const double q0[3] = {0.0, 0.0, 0.0};
    const auto x = triatomic(kEckartOffset, q0);
    Model m;
    ASSERT_NO_FATAL_FAILURE(
        train(m, 3, oracle, triatomicGrid(kEckartOffset, q0, 0.06)));

    // At a stationary point H = J^T diag(V'') J in the distances.
    const Eigen::Matrix<double, 3, 9> J = distanceJacobian(x.data());
    const Eigen::Vector3d curvature(-2.0 * kEckartV0 / (kEckartA * kEckartA),
                                    kEckartK, kEckartK);
    const Eigen::Matrix<double, 9, 9, Eigen::RowMajor> H =
        J.transpose() * curvature.asDiagonal() * J;
    gpr_htst_half_t exact = freshHalf();
    ASSERT_EQ(
        gpr_htst_half_from_hessian(nullptr, nullptr, 0, H.data(), x.data(), 9,
                                   GPR_HTST_SADDLE, nullptr, &exact),
        GPR_SUCCESS);
    ASSERT_EQ(exact.status, GPR_HTST_OK);
    EXPECT_EQ(exact.n_projected, 6);
    EXPECT_EQ(exact.n_modes, 2);

    const Pair p = refinedAndMeasured(m.model, oracle, x, GPR_HTST_SADDLE);
    printRow("eckart saddle", p);
    std::printf("[htst] %-22s analytic %.6f\n", "eckart saddle", exact.ln_sum);
    EXPECT_EQ(p.measured.status, GPR_HTST_OK);
    EXPECT_EQ(p.measured_calls, 18);
    EXPECT_EQ(p.measured.oracle_calls, 18);
    // Central differences with h = 1e-3 are O(h^2) from the analytic value.
    EXPECT_NEAR(p.measured.ln_sum, exact.ln_sum, 1e-5);
    EXPECT_NEAR(p.measured.imaginary_frequency, exact.imaginary_frequency,
                1e-5 * exact.imaginary_frequency);
    EXPECT_EQ(p.refined.status, GPR_HTST_OK);
    EXPECT_EQ(p.refined.source, GPR_HTST_SOURCE_REFINED);
    EXPECT_EQ(p.refined.converged, 1);
    EXPECT_NEAR(p.refined.ln_sum, p.measured.ln_sum, 5e-3);
    EXPECT_EQ(p.refined.oracle_calls, p.refined_calls);
    EXPECT_EQ(p.refined_calls, 6);
}

TEST(CapiHarmonicPrefactor, MullerBrownMinimumAndSaddle)
{
    const Triatomic mb{mullerBrownInternal, kMbOffset};
    Counted oracle;
    oracle.triatomic = &mb;
    const auto minimum = triatomic(kMbOffset, kMbMinimum);
    const auto saddle = triatomic(kMbOffset, kMbSaddle);
    Model at_minimum, at_saddle;
    ASSERT_NO_FATAL_FAILURE(train(at_minimum, 3, oracle,
                                  triatomicGrid(kMbOffset, kMbMinimum, 0.05)));
    ASSERT_NO_FATAL_FAILURE(
        train(at_saddle, 3, oracle, triatomicGrid(kMbOffset, kMbSaddle, 0.05)));
    const Pair a =
        refinedAndMeasured(at_minimum.model, oracle, minimum, GPR_HTST_MINIMUM);
    const Pair s =
        refinedAndMeasured(at_saddle.model, oracle, saddle, GPR_HTST_SADDLE);
    printRow("muller-brown minimum", a);
    printRow("muller-brown saddle", s);
    for (const Pair* p: {&a, &s}) {
        EXPECT_EQ(p->measured.status, GPR_HTST_OK);
        EXPECT_EQ(p->refined.status, GPR_HTST_OK);
        EXPECT_EQ(p->measured_calls, 18);
        EXPECT_EQ(p->refined_calls, 6);
        EXPECT_NEAR(p->refined.ln_sum, p->measured.ln_sum, 5e-3);
    }
    EXPECT_EQ(a.measured.n_modes, 3);
    EXPECT_EQ(s.measured.n_modes, 2);

    double ln_nu = 0.0, ln_nu_std = 0.0, ref_nu = 0.0, ref_std = 0.0;
    ASSERT_EQ(gpr_htst_ln_prefactor(&a.refined, &s.refined, &ln_nu, &ln_nu_std),
              GPR_SUCCESS);
    ASSERT_EQ(
        gpr_htst_ln_prefactor(&a.measured, &s.measured, &ref_nu, &ref_std),
        GPR_SUCCESS);
    EXPECT_EQ(ref_std, 0.0);
    std::printf(
        "[htst] muller-brown ln nu refined %.6f +- %.2e measured "
        "%.6f\n",
        ln_nu, ln_nu_std, ref_nu);
    EXPECT_NEAR(ln_nu, ref_nu, 1e-2);

    // The surrogate costs nothing and says whether it is converged.
    gpr_htst_options_t surrogate = withMode(GPR_HTST_SURROGATE);
    gpr_htst_half_t half = freshHalf();
    std::vector<double> frequencies(9);
    std::vector<int> flags(9, 7);
    oracle.calls = 0;
    ASSERT_EQ(gpr_htst_half(at_minimum.model, nullptr, nullptr, &surrogate,
                            nullptr, 0, minimum.data(), 9, GPR_HTST_MINIMUM,
                            frequencies.data(), flags.data(), &half),
              GPR_SUCCESS);
    EXPECT_EQ(oracle.calls, 0);
    EXPECT_EQ(half.source, GPR_HTST_SOURCE_SURROGATE);
    EXPECT_EQ(half.oracle_calls, 0);
    EXPECT_EQ(half.n_measured, 0);
    EXPECT_GT(half.ln_sum_std, 0.0);
    for (int i = 0; i < 9; ++i)
        EXPECT_EQ(flags[static_cast<std::size_t>(i)], 0);
    for (int i = 3; i < 9; ++i)
        EXPECT_EQ(frequencies[static_cast<std::size_t>(i)], 0.0);
}

TEST(CapiHarmonicPrefactor, LooserToleranceMeasuresFewerDirections)
{
    // Pinned counts: at 1e-3 every vibrational direction of the triatomic
    // is measured (3 modes, 6 calls); at 5e-2 the GP spread of the last
    // mode is below the tolerance and one direction is left to the model.
    const Triatomic mb{mullerBrownInternal, kMbOffset};
    Counted oracle;
    oracle.triatomic = &mb;
    const auto minimum = triatomic(kMbOffset, kMbMinimum);
    Model m;
    ASSERT_NO_FATAL_FAILURE(
        train(m, 3, oracle, triatomicGrid(kMbOffset, kMbMinimum, 0.05)));
    gpr_htst_options_t options = withMode(GPR_HTST_REFINED);
    const Pair tight =
        refinedAndMeasured(m.model, oracle, minimum, GPR_HTST_MINIMUM);
    options.tolerance = 5e-2;
    const Pair loose = refinedAndMeasured(
        m.model, oracle, minimum, GPR_HTST_MINIMUM, nullptr, 0, &options);
    printRow("mb minimum tol 1e-3", tight);
    printRow("mb minimum tol 5e-2", loose);
    EXPECT_EQ(tight.refined_calls, 6);
    EXPECT_EQ(tight.refined.n_measured, 3);
    EXPECT_EQ(loose.refined_calls, 4);
    EXPECT_EQ(loose.refined.n_measured, 2);
    EXPECT_EQ(loose.refined.converged, 1);
    EXPECT_GT(loose.refined.ln_sum_std, 0.0);
    EXPECT_LT(loose.refined.ln_sum_std, options.tolerance);
    EXPECT_LT(std::abs(loose.refined.ln_sum - loose.measured.ln_sum),
              options.tolerance);
}

TEST(CapiHarmonicPrefactor, MeasuredBudgetReportsNotConverged)
{
    const Triatomic mb{mullerBrownInternal, kMbOffset};
    Counted oracle;
    oracle.triatomic = &mb;
    const auto minimum = triatomic(kMbOffset, kMbMinimum);
    Model m;
    ASSERT_NO_FATAL_FAILURE(
        train(m, 3, oracle, triatomicGrid(kMbOffset, kMbMinimum, 0.05)));
    gpr_htst_options_t options = withMode(GPR_HTST_REFINED);
    options.max_measured = 1;
    options.tolerance = 1e-12;
    gpr_htst_half_t half = freshHalf();
    std::vector<int> flags(9, 7);
    ASSERT_EQ(gpr_htst_half(m.model, countedOracle, &oracle, &options, nullptr,
                            0, minimum.data(), 9, GPR_HTST_MINIMUM, nullptr,
                            flags.data(), &half),
              GPR_SUCCESS);
    EXPECT_EQ(half.status, GPR_HTST_NOT_CONVERGED);
    EXPECT_EQ(half.converged, 0);
    EXPECT_EQ(half.n_measured, 1);
    EXPECT_EQ(half.oracle_calls, 2);
    EXPECT_EQ(oracle.calls, 2);
    int inside = 0;
    for (const int flag: flags)
        inside += flag;
    EXPECT_LE(inside, 1);
    // Still a usable half for ln nu, with its spread.
    EXPECT_TRUE(std::isfinite(half.ln_sum));
    EXPECT_GT(half.ln_sum_std, 0.0);
}

TEST(CapiHarmonicPrefactor, RefinedHalfIsIndependentOfTheLinalgThreadCount)
{
    const Triatomic mb{mullerBrownInternal, kMbOffset};
    Counted oracle;
    oracle.triatomic = &mb;
    const auto saddle = triatomic(kMbOffset, kMbSaddle);
    Model m;
    ASSERT_NO_FATAL_FAILURE(
        train(m, 3, oracle, triatomicGrid(kMbOffset, kMbSaddle, 0.05)));
    gpr_htst_options_t options = withMode(GPR_HTST_REFINED);
    std::vector<gpr_htst_half_t> halves;
    std::vector<std::vector<double>> frequencies;
    for (const int threads: {1, 4, 1}) {
        ASSERT_EQ(gpr_set_linalg_threads(threads), GPR_SUCCESS);
        gpr_htst_half_t half = freshHalf();
        std::vector<double> f(9);
        ASSERT_EQ(gpr_htst_half(m.model, countedOracle, &oracle, &options,
                                nullptr, 0, saddle.data(), 9, GPR_HTST_SADDLE,
                                f.data(), nullptr, &half),
                  GPR_SUCCESS);
        halves.push_back(half);
        frequencies.push_back(f);
    }
    gpr_set_linalg_threads(1);
    for (std::size_t i = 1; i < halves.size(); ++i) {
        EXPECT_EQ(halves[i].ln_sum, halves[0].ln_sum);
        EXPECT_EQ(halves[i].ln_sum_std, halves[0].ln_sum_std);
        EXPECT_EQ(halves[i].oracle_calls, halves[0].oracle_calls);
        EXPECT_EQ(frequencies[i], frequencies[0]);
    }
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

std::vector<double> pentagonalBipyramid()
{
    const double a = 1.12, R = a / (2.0 * std::sin(kTwoPi / 10.0));
    const double h = std::sqrt(a * a - R * R);
    std::vector<double> x;
    for (int k = 0; k < 5; ++k)
        x.insert(x.end(), {R * std::cos(kTwoPi * k / 5.0),
                           R * std::sin(kTwoPi * k / 5.0), 0.0});
    x.insert(x.end(), {0.0, 0.0, h});
    x.insert(x.end(), {0.0, 0.0, -h});
    // Break the symmetry a little so the minimizer has work to do.
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] += 0.02 * std::sin(1.7 * static_cast<double>(i) + 0.3);
    return x;
}

struct Minimized {
    std::vector<double> x;
    int n_oracle_calls = 0;
    int callback_calls = 0;
    int converged = 0;
};

Minimized minimize(Counted& oracle, gpr_atoms_t atoms,
                   const std::vector<double>& start)
{
    Minimized out;
    const int d = static_cast<int>(start.size());
    out.x.resize(start.size());
    gpr_minimize_config_t config = gpr_minimize_config_defaults();
    config.verbose = 0;
    config.conv_tol = 1e-4;
    double e = 0.0;
    std::vector<double> g(start.size());
    oracle.calls = 0;
    EXPECT_EQ(gpr_minimize(countedOracle, &oracle, start.data(), d, atoms,
                           &config, out.x.data(), &e, g.data(), &out.converged,
                           &out.n_oracle_calls),
              GPR_SUCCESS)
        << gpr_last_error();
    out.callback_calls = oracle.calls;
    return out;
}

// MinimizerComputesItsHalfByDefault pins rgmin L-BFGS convergence and the
// refined call counts of that minimum. It is not built when USE_RGMIN is
// off. The builtin steepest descent still stores a surrogate half, or a
// stated reason it could not.
#ifdef USE_RGMIN
TEST(CapiHarmonicPrefactor, MinimizerComputesItsHalfByDefault)
{
    Counted oracle;
    oracle.lj_atoms = 7;
    oracle.epsilon = kLjEpsilon;
    oracle.sigma = kLjSigma;
    gpr_atoms_t atoms = gpr_atoms_create_simple(7);
    ASSERT_NE(atoms, nullptr);
    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);

    // Default: a surrogate half from the search's own evaluations.
    const Minimized plain = minimize(oracle, atoms, pentagonalBipyramid());
    ASSERT_EQ(plain.converged, 1);
    EXPECT_EQ(plain.callback_calls, plain.n_oracle_calls);
    gpr_htst_half_t surrogate = freshHalf();
    ASSERT_EQ(gpr_search_prefactor(GPR_HTST_REACTANT, &surrogate, nullptr,
                                   nullptr, 0),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(surrogate.kind, GPR_HTST_MINIMUM);
    EXPECT_EQ(surrogate.source, GPR_HTST_SOURCE_SURROGATE);
    EXPECT_EQ(surrogate.oracle_calls, 0);
    EXPECT_EQ(surrogate.n_coords, 21);
    EXPECT_NE(surrogate.status, GPR_HTST_UNAVAILABLE);
    gpr_htst_half_t none = freshHalf();
    EXPECT_EQ(
        gpr_search_prefactor(GPR_HTST_TRANSITION, &none, nullptr, nullptr, 0),
        GPR_ERR_UNSUPPORTED);

    // Refined on request: the extra calls reach the callback and are
    // counted in the half only.
    gpr_htst_options_t options = withMode(GPR_HTST_REFINED);
    ASSERT_EQ(gpr_request_prefactor(&options, nullptr, 0), GPR_SUCCESS);
    const Minimized again = minimize(oracle, atoms, pentagonalBipyramid());
    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);
    EXPECT_EQ(again.x, plain.x);
    gpr_htst_half_t refined = freshHalf();
    std::vector<double> frequencies(21);
    std::vector<int> flags(21);
    ASSERT_EQ(gpr_search_prefactor_checked(GPR_HTST_REACTANT, &refined,
                                           frequencies.data(), 21, flags.data(),
                                           21, 21),
              GPR_SUCCESS);
    EXPECT_EQ(refined.source, GPR_HTST_SOURCE_REFINED);
    EXPECT_EQ(again.callback_calls,
              again.n_oracle_calls + refined.oracle_calls);
    EXPECT_EQ(again.n_oracle_calls, plain.n_oracle_calls);

    Pair p;
    p.refined = refined;
    p.refined_calls = refined.oracle_calls;
    gpr_htst_options_t measured = withMode(GPR_HTST_MEASURED);
    oracle.calls = 0;
    ASSERT_EQ(gpr_htst_half(nullptr, countedOracle, &oracle, &measured, nullptr,
                            0, plain.x.data(), 21, GPR_HTST_MINIMUM, nullptr,
                            nullptr, &p.measured),
              GPR_SUCCESS);
    p.measured_calls = oracle.calls;
    printRow("lj7 minimum (search)", p);
    std::printf("[htst] %-22s surrogate %.6f std %.2e\n", "lj7 minimum",
                surrogate.ln_sum, surrogate.ln_sum_std);
    EXPECT_EQ(p.measured.status, GPR_HTST_OK);
    EXPECT_EQ(p.measured.n_modes, 15);
    EXPECT_EQ(p.measured_calls, 42);
    EXPECT_EQ(refined.status, GPR_HTST_OK);
    EXPECT_NEAR(refined.ln_sum, p.measured.ln_sum, 5e-3);
    // Fifteen vibrations of the heptamer, all measured at 1e-3.
    EXPECT_EQ(refined.oracle_calls, 30);
    gpr_atoms_destroy(atoms);
}
#else
TEST(CapiHarmonicPrefactor, MinimizerReportsSurrogateHalfWithoutRgmin)
{
    Counted oracle;
    oracle.lj_atoms = 7;
    oracle.epsilon = kLjEpsilon;
    oracle.sigma = kLjSigma;
    gpr_atoms_t atoms = gpr_atoms_create_simple(7);
    ASSERT_NE(atoms, nullptr);
    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);

    const Minimized plain = minimize(oracle, atoms, pentagonalBipyramid());
    EXPECT_EQ(plain.callback_calls, plain.n_oracle_calls);
    gpr_htst_half_t surrogate = freshHalf();
    ASSERT_EQ(gpr_search_prefactor(GPR_HTST_REACTANT, &surrogate, nullptr,
                                   nullptr, 0),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(surrogate.kind, GPR_HTST_MINIMUM);
    EXPECT_EQ(surrogate.source, GPR_HTST_SOURCE_SURROGATE);
    EXPECT_EQ(surrogate.oracle_calls, 0);
    EXPECT_EQ(surrogate.n_coords, 21);
    if (surrogate.status == GPR_HTST_UNAVAILABLE) {
        EXPECT_FALSE(std::string(gpr_last_error()).empty());
    } else {
        EXPECT_TRUE(surrogate.status == GPR_HTST_OK ||
                    surrogate.status == GPR_HTST_NOT_CONVERGED ||
                    surrogate.status == GPR_HTST_WRONG_INDEX);
    }
    gpr_atoms_destroy(atoms);
}
#endif

/// Descent of the oracle to a gradient norm of 1e-9 at a local minimum.
///
/// Barzilai–Borwein sizes its step with s·y. Scalar Eigen's summation
/// order replaces packet order in that dot, and the walk stops on a saddle
/// (negative Cartesian curvature, eight real modes). A step is accepted
/// only when the oracle energy falls. A negative eigenvector is followed
/// when the gradient stall is a saddle. The last fall is smaller than one
/// ulp of the double pair sum: the Newton step along the gradient is kept
/// when the doubles tie and that sum, evaluated in long double, is lower.
std::vector<double> relax(Counted& oracle, std::vector<double> x)
{
    const int d = static_cast<int>(x.size());
    Eigen::Map<Eigen::VectorXd> xv(x.data(), d);
    Eigen::VectorXd g(d), trial_g(d), trial(d);
    double e = 0.0, trial_e = 0.0, step = 1e-2;
    countedOracle(d, x.data(), &e, g.data(), &oracle);

    auto descend = [&]() {
        for (int it = 0; it < 100000 && g.norm() >= 1e-9; ++it) {
            trial = xv - step * g;
            countedOracle(d, trial.data(), &trial_e, trial_g.data(), &oracle);
            if (!(trial_e < e)) {
                step *= 0.5;
                if (step < 1e-18) return;
                continue;
            }
            xv = trial;
            g = trial_g;
            e = trial_e;
            if (step < 0.5) step *= 1.5;
        }
    };
    // Most negative Cartesian curvature below the rigid-mode floor, or an
    // empty vector when every eigenvalue is a minimum's.
    auto soft_mode = [&]() {
        const double h = 1e-5;
        Eigen::MatrixXd hessian(d, d);
        for (int j = 0; j < d; ++j) {
            Eigen::VectorXd plus = xv, minus = xv, gp(d), gm(d);
            double ep = 0.0, em = 0.0;
            plus(j) += h;
            minus(j) -= h;
            countedOracle(d, plus.data(), &ep, gp.data(), &oracle);
            countedOracle(d, minus.data(), &em, gm.data(), &oracle);
            hessian.col(j) = (gp - gm) / (2.0 * h);
        }
        hessian = 0.5 * (hessian + hessian.transpose());
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(hessian);
        if (solver.info() != Eigen::Success || solver.eigenvalues()(0) >= -1e-6)
            return Eigen::VectorXd();
        return Eigen::VectorXd(solver.eigenvectors().col(0));
    };

    for (int round = 0; round < 6; ++round) {
        descend();
        const Eigen::VectorXd mode = soft_mode();
        if (mode.size() == 0) break;
        double best_e = e;
        Eigen::VectorXd best_x = xv, best_g = g;
        bool left = false;
        for (const double sign: {1.0, -1.0}) {
            double length = 1e-1;
            for (int k = 0; k < 16; ++k) {
                trial = xv + sign * length * mode;
                countedOracle(d, trial.data(), &trial_e, trial_g.data(),
                              &oracle);
                if (trial_e < best_e) {
                    best_e = trial_e;
                    best_x = trial;
                    best_g = trial_g;
                    left = true;
                }
                length *= 0.5;
            }
        }
        if (!left) break;
        xv = best_x;
        g = best_g;
        e = best_e;
        step = 1e-2;
    }
    // Lennard-Jones pair sum in the same order as lj_energy_gradient. Long
    // double resolves the drop that rounds away in the double accumulator.
    auto pair_energy = [&](const double* pos) -> long double {
        const int n = oracle.lj_atoms;
        const long double eps = oracle.epsilon;
        const long double sig = oracle.sigma;
        long double energy = 0.0L;
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                const long double dx =
                    static_cast<long double>(pos[3 * j]) - pos[3 * i];
                const long double dy =
                    static_cast<long double>(pos[3 * j + 1]) - pos[3 * i + 1];
                const long double dz =
                    static_cast<long double>(pos[3 * j + 2]) - pos[3 * i + 2];
                const long double r2 = dx * dx + dy * dy + dz * dz;
                const long double sr2 = (sig * sig) / r2;
                const long double sr6 = sr2 * sr2 * sr2;
                const long double sr12 = sr6 * sr6;
                energy += 4.0L * eps * (sr12 - sr6);
            }
        }
        return energy;
    };
    for (int pass = 0; pass < 4 && g.norm() >= 1e-9; ++pass) {
        const double h = 1e-3;
        trial = xv - h * g;
        countedOracle(d, trial.data(), &trial_e, trial_g.data(), &oracle);
        const double gg = g.squaredNorm();
        const double gHg = (gg - trial_g.dot(g)) / h;
        if (!(gHg > 0.0)) break;
        const double alpha = gg / gHg;
        const long double e_ld = pair_energy(xv.data());
        bool took = false;
        for (int k = 0; k <= 80; ++k) {
            const double s = alpha * (1.0 - 0.005 * static_cast<double>(k));
            if (!(s > 0.0)) break;
            trial = xv - s * g;
            countedOracle(d, trial.data(), &trial_e, trial_g.data(), &oracle);
            const bool fell = trial_e < e || (trial_e == e &&
                                              pair_energy(trial.data()) < e_ld);
            if (!fell) continue;
            xv = trial;
            g = trial_g;
            e = trial_e;
            took = true;
            break;
        }
        if (!took) break;
    }
    EXPECT_LT(g.norm(), 1e-9);
    return x;
}

TEST(CapiHarmonicPrefactor, BeadClusterMinimumWithMolecularMasses)
{
    // H + CH4 masses on the six-site bead cluster relaxed from the first
    // bead, frequencies in rad/s for eV, Angstrom and amu.
    const auto rows = beadRows();
    ASSERT_EQ(rows.size(), 160U) << "set GPR_TEST_SOURCE_ROOT";
    Counted oracle;
    oracle.lj_atoms = 6;
    oracle.epsilon = kBeadEpsilon;
    oracle.sigma = kBeadSigma;
    const auto minimum = relax(oracle, rows[0]);
    std::vector<std::vector<double>> points{minimum};
    for (int k = 0; k < 24; ++k) {
        std::vector<double> p = minimum;
        for (std::size_t i = 0; i < p.size(); ++i)
            p[i] += 0.04 *
                    std::sin(0.37 * static_cast<double>(k * 18 + i) + 1.3 * k);
        points.push_back(p);
    }
    Model m;
    ASSERT_NO_FATAL_FAILURE(train(m, 6, oracle, points));
    const double masses[6] = {1.00794, 12.0107, 1.00794,
                              1.00794, 1.00794, 1.00794};
    gpr_htst_options_t options = withMode(GPR_HTST_REFINED);
    options.omega_scale = GPR_HTST_OMEGA_EV_ANGSTROM_AMU;
    const Pair p = refinedAndMeasured(m.model, oracle, minimum,
                                      GPR_HTST_MINIMUM, masses, 6, &options);
    printRow("bead cluster minimum", p);
    EXPECT_EQ(p.measured.status, GPR_HTST_OK);
    EXPECT_EQ(p.measured.n_projected, 6);
    EXPECT_EQ(p.measured.n_modes, 12);
    EXPECT_EQ(p.measured_calls, 36);
    EXPECT_EQ(p.refined.status, GPR_HTST_OK);
    EXPECT_NEAR(p.refined.ln_sum, p.measured.ln_sum, 5e-3);
    EXPECT_EQ(p.refined_calls, 24);

    // Unit masses shift every ln nu_i by ln sqrt(m) of its mode only:
    // the masses are applied, not ignored.
    gpr_htst_options_t measured = withMode(GPR_HTST_MEASURED);
    measured.omega_scale = options.omega_scale;
    gpr_htst_half_t unit = freshHalf();
    ASSERT_EQ(gpr_htst_half(nullptr, countedOracle, &oracle, &measured, nullptr,
                            0, minimum.data(), 18, GPR_HTST_MINIMUM, nullptr,
                            nullptr, &unit),
              GPR_SUCCESS);
    EXPECT_GT(unit.ln_sum, p.measured.ln_sum);
}

TEST(CapiHarmonicPrefactor, ClassicPotentialNebReportsRequestedHalves)
{
    const Triatomic mb{mullerBrownScaledInternal, kMbOffset};
    Counted oracle;
    oracle.triatomic = &mb;
    constexpr double kMbOther[3] = {-0.050010822998206, 0.466694104871972, 0.0};
    const auto reactant = triatomic(kMbOffset, kMbMinimum);
    const auto product = triatomic(kMbOffset, kMbOther);
    const int atomic_nrs[3] = {1, 1, 1};
    const double box[9] = {};
    gpr_potential_t potential = gpr_potential_from_force(countedForce, &oracle);
    ASSERT_NE(potential, nullptr);
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_STANDARD;
    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);
    gpr_neb_t neb =
        gpr_neb_search_potential(potential, atomic_nrs, box, reactant.data(),
                                 product.data(), 9, 5, &config);
    ASSERT_NE(neb, nullptr) << gpr_last_error();
    for (int point = 0; point < 3; ++point) {
        gpr_htst_half_t half = freshHalf();
        EXPECT_EQ(
            gpr_neb_result_prefactor(neb, point, &half, nullptr, nullptr, 0),
            GPR_SUCCESS);
        EXPECT_EQ(half.n_coords, 9);
    }
    gpr_neb_result_destroy(neb);
    gpr_potential_destroy(potential);
}

void mullerBrown2D(int n, const double* x, double* e, double* g, void* data)
{
    ++*static_cast<int*>(data);
    ASSERT_EQ(n, 2);
    ASSERT_EQ(gpr_potential_muller_brown(x, e, g), GPR_SUCCESS);
}

TEST(CapiHarmonicPrefactor, TwoDimensionalSearchSkipsRequestedHalves)
{
    // Two coordinates are not a whole number of atoms, so no surrogate can be
    // fitted. The search runs, stores no halves and consumes the request.
    constexpr double kReactant[2] = {-0.558224, 1.441726};
    constexpr double kProduct[2] = {0.623499, 0.028038};
    int calls = 0;
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_STANDARD;
    config.max_outer_iter = 5;
    config.verbose = 0;
    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);
    gpr_neb_t neb = gpr_neb_search(mullerBrown2D, &calls, kReactant, kProduct,
                                   2, 5, &config);
    ASSERT_NE(neb, nullptr) << gpr_last_error();
    EXPECT_GT(calls, 0);
    for (int point = 0; point < 3; ++point) {
        gpr_htst_half_t half = freshHalf();
        EXPECT_EQ(
            gpr_neb_result_prefactor(neb, point, &half, nullptr, nullptr, 0),
            GPR_ERR_UNSUPPORTED);
        EXPECT_EQ(gpr_search_prefactor(point, &half, nullptr, nullptr, 0),
                  GPR_ERR_UNSUPPORTED);
    }
    gpr_neb_result_destroy(neb);

    calls = 0;
    neb = gpr_neb_search(mullerBrown2D, &calls, kReactant, kProduct, 2, 5,
                         &config);
    ASSERT_NE(neb, nullptr) << gpr_last_error();
    gpr_neb_result_destroy(neb);
}

TEST(CapiHarmonicPrefactor, NonAtomicMinimizerRequestIsRefusedAtEntry)
{
    // Unlike the classic NEB, gpr_minimize has no surface-only path: an
    // opted-in request on coordinates that are not whole atoms is an
    // argument error before any oracle call, with or without masses.
    constexpr double kStart[2] = {-0.5, 1.4};
    gpr_atoms_t atoms = gpr_atoms_create_simple(1);
    ASSERT_NE(atoms, nullptr);
    gpr_minimize_config_t min_cfg = gpr_minimize_config_defaults();
    min_cfg.verbose = 0;
    min_cfg.max_iter = 50;
    min_cfg.max_oracle_calls = 20;
    double x_out[2] = {}, g_out[2] = {};
    double e_out = 0.0;
    int converged = 0, n_calls = 0;
    const auto minimize = [&](int& calls) {
        return gpr_minimize(mullerBrown2D, &calls, kStart, 2, atoms, &min_cfg,
                            x_out, &e_out, g_out, &converged, &n_calls);
    };
    const double one_mass[1] = {1.0};
    for (const bool with_masses: {false, true}) {
        ASSERT_EQ(
            gpr_request_prefactor(nullptr, with_masses ? one_mass : nullptr,
                                  with_masses ? 1 : 0),
            GPR_SUCCESS);
        int calls = 0;
        EXPECT_EQ(minimize(calls), GPR_ERR_INVALID_ARG) << with_masses;
        EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
        EXPECT_EQ(calls, 0) << with_masses;
        EXPECT_NE(std::string(gpr_last_error()).find("whole number of atoms"),
                  std::string::npos)
            << gpr_last_error();
        gpr_htst_half_t half = freshHalf();
        EXPECT_EQ(
            gpr_search_prefactor(GPR_HTST_REACTANT, &half, nullptr, nullptr, 0),
            GPR_ERR_UNSUPPORTED);
    }

    // The refused request is dropped, so the next unrequested run proceeds.
    int calls = 0;
    EXPECT_EQ(minimize(calls), GPR_SUCCESS) << gpr_last_error();
    EXPECT_GT(calls, 0);
    gpr_atoms_destroy(atoms);
}

TEST(CapiHarmonicPrefactor, GpNebReportsAllThreeHalves)
{
    const Triatomic mb{mullerBrownScaledInternal, kMbOffset};
    Counted oracle;
    oracle.triatomic = &mb;
    // Minimum A to the intermediate minimum: one barrier, kMbSaddle.
    constexpr double kMbOther[3] = {-0.050010822998206, 0.466694104871972, 0.0};
    const auto reactant = triatomic(kMbOffset, kMbMinimum);
    const auto product = triatomic(kMbOffset, kMbOther);
    gpr_atoms_t atoms = gpr_atoms_create_simple(3);
    ASSERT_NE(atoms, nullptr);
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.verbose = 0;
    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);
    oracle.calls = 0;
    gpr_neb_t neb =
        gpr_neb_search_gp(countedOracle, &oracle, atoms, nullptr,
                          reactant.data(), product.data(), 9, 5, &config);
    ASSERT_NE(neb, nullptr) << gpr_last_error();
    EXPECT_EQ(oracle.calls, gpr_neb_result_oracle_calls(neb));
#ifdef USE_RGMIN
    // RgLbfgs. Eighteen: oracle call 15 is the rgmin L-BFGS force at which
    // CurvatureStepCap sees a saturated 0.1 Å step that did not lower
    // the residual (kappa about 18.32 eV/A^2, force motion about 1.19).
    // The next cap is 1/kappa, about 0.0546 Å, and that shorter step
    // needs one more true-force evaluation. With the cap disabled this
    // search stops at 17. InternalLbfgs takes a different number of
    // potential evaluations, so this count is not built when USE_RGMIN
    // is off.
    EXPECT_EQ(oracle.calls, 18);
#else
    // InternalLbfgs (-Duse_rgmin=disabled). The count of 18 belongs to
    // the rgmin stepper and is not built here. The result still records
    // every callback, and the three halves are read below.
    EXPECT_GT(gpr_neb_result_oracle_calls(neb), 0);
#endif
    std::printf("[htst] neb calls %d\n", oracle.calls);
    gpr_htst_half_t halves[3];
    for (int point = 0; point < 3; ++point) {
        halves[point] = freshHalf();
        std::vector<double> frequencies(9);
        ASSERT_EQ(gpr_neb_result_prefactor_checked(neb, point, &halves[point],
                                                   frequencies.data(), 9,
                                                   nullptr, 0, 9),
                  GPR_SUCCESS)
            << gpr_last_error();
        gpr_htst_half_t same = freshHalf();
        ASSERT_EQ(gpr_search_prefactor(point, &same, nullptr, nullptr, 0),
                  GPR_SUCCESS);
        EXPECT_EQ(std::memcmp(&same, &halves[point], sizeof same), 0);
        EXPECT_EQ(halves[point].oracle_calls, 0);
        EXPECT_EQ(halves[point].n_coords, 9);
        std::printf(
            "[htst] neb point %d kind %d source %d status %d ln_sum "
            "%.6f std %.2e\n",
            point, halves[point].kind, halves[point].source,
            halves[point].status, halves[point].ln_sum,
            halves[point].ln_sum_std);
    }
    EXPECT_EQ(halves[GPR_HTST_REACTANT].kind, GPR_HTST_MINIMUM);
    EXPECT_EQ(halves[GPR_HTST_TRANSITION].kind, GPR_HTST_SADDLE);
    EXPECT_EQ(halves[GPR_HTST_PRODUCT].kind, GPR_HTST_MINIMUM);
    EXPECT_EQ(halves[GPR_HTST_REACTANT].source, GPR_HTST_SOURCE_SURROGATE);
    for (const int n_coords: {-1, std::numeric_limits<int>::min()}) {
        gpr_htst_half_t rejected = freshHalf();
        std::vector<double> frequencies(9);
        std::vector<int> measured(9);
        EXPECT_EQ(gpr_neb_result_prefactor(neb, GPR_HTST_REACTANT, &rejected,
                                           nullptr, nullptr, n_coords),
                  GPR_ERR_INVALID_ARG);
        EXPECT_EQ(gpr_neb_result_prefactor(neb, GPR_HTST_REACTANT, &rejected,
                                           frequencies.data(), measured.data(),
                                           n_coords),
                  GPR_ERR_INVALID_ARG);
        EXPECT_EQ(
            gpr_neb_result_prefactor_checked(
                neb, GPR_HTST_REACTANT, &rejected, frequencies.data(),
                frequencies.size(), measured.data(), measured.size(), n_coords),
            GPR_ERR_INVALID_ARG);
        EXPECT_EQ(
            gpr_neb_result_prefactor_checked(neb, GPR_HTST_REACTANT, &rejected,
                                             nullptr, 0, nullptr, 0, n_coords),
            GPR_ERR_INVALID_ARG);
        EXPECT_EQ(
            gpr_search_prefactor(GPR_HTST_REACTANT, &rejected,
                                 frequencies.data(), measured.data(), n_coords),
            GPR_ERR_INVALID_ARG);
        EXPECT_EQ(
            gpr_search_prefactor_checked(
                GPR_HTST_REACTANT, &rejected, frequencies.data(),
                frequencies.size(), measured.data(), measured.size(), n_coords),
            GPR_ERR_INVALID_ARG);
    }
    const int default_calls = oracle.calls;
    gpr_neb_result_destroy(neb);

    // Refined on request: the band is the same, every half matches the
    // measured Hessian at its point, and the callback sees the band's calls
    // plus the halves' own.
    gpr_htst_options_t refine = withMode(GPR_HTST_REFINED);
    ASSERT_EQ(gpr_request_prefactor(&refine, nullptr, 0), GPR_SUCCESS);
    oracle.calls = 0;
    neb = gpr_neb_search_gp(countedOracle, &oracle, atoms, nullptr,
                            reactant.data(), product.data(), 9, 5, &config);
    ASSERT_NE(neb, nullptr) << gpr_last_error();
    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);
    EXPECT_EQ(gpr_neb_result_oracle_calls(neb), default_calls);
    std::vector<double> climbing(9);
    ASSERT_EQ(
        gpr_neb_result_image_positions(
            neb, gpr_neb_result_max_energy_image(neb), climbing.data(), 9),
        GPR_SUCCESS);
    const std::vector<double>* at[3] = {&reactant, &climbing, &product};
    int half_calls = 0;
    for (int point = 0; point < 3; ++point) {
        Pair p;
        ASSERT_EQ(gpr_neb_result_prefactor(neb, point, &p.refined, nullptr,
                                           nullptr, 9),
                  GPR_SUCCESS);
        half_calls += p.refined.oracle_calls;
        p.refined_calls = p.refined.oracle_calls;
        const int calls_before = oracle.calls;
        gpr_htst_options_t measured = withMode(GPR_HTST_MEASURED);
        ASSERT_EQ(gpr_htst_half(nullptr, countedOracle, &oracle, &measured,
                                nullptr, 0, at[point]->data(), 9,
                                p.refined.kind, nullptr, nullptr, &p.measured),
                  GPR_SUCCESS);
        p.measured_calls = oracle.calls - calls_before;
        oracle.calls = calls_before;
        printRow(point == GPR_HTST_TRANSITION ? "neb climbing image"
                                              : "neb endpoint",
                 p);
        EXPECT_EQ(p.refined.source, GPR_HTST_SOURCE_REFINED);
        EXPECT_EQ(p.refined.status, GPR_HTST_OK);
        EXPECT_EQ(p.measured.status, GPR_HTST_OK);
        EXPECT_NEAR(p.refined.ln_sum, p.measured.ln_sum, 5e-3);
        EXPECT_EQ(p.refined_calls, 6);
    }
    EXPECT_EQ(oracle.calls, default_calls + half_calls);
    gpr_neb_result_destroy(neb);

    // A certified band reuses its measured index stencil for the saddle.
    // The certificate runs every pass on one session, so resumed passes
    // keep the rows they measured instead of refitting three tied
    // endpoints. This band then takes 47 oracle calls; an empty model on
    // each pass took default_calls + 18.
    ASSERT_EQ(gpr_neb_request_index_certificate(1, 0.0), GPR_SUCCESS);
    oracle.calls = 0;
    neb = gpr_neb_search_gp(countedOracle, &oracle, atoms, nullptr,
                            reactant.data(), product.data(), 9, 5, &config);
    ASSERT_NE(neb, nullptr) << gpr_last_error();
    EXPECT_EQ(oracle.calls, gpr_neb_result_oracle_calls(neb));
    EXPECT_EQ(oracle.calls, 47);
    gpr_htst_half_t stencil = freshHalf();
    std::vector<int> flags(9);
    ASSERT_EQ(gpr_neb_result_prefactor(neb, GPR_HTST_TRANSITION, &stencil,
                                       nullptr, flags.data(), 9),
              GPR_SUCCESS);
    std::printf(
        "[htst] neb stencil saddle status %d ln_sum %.6f calls %d "
        "(band %d)\n",
        stencil.status, stencil.ln_sum, stencil.oracle_calls, oracle.calls);
    EXPECT_EQ(stencil.status, GPR_HTST_OK);
    EXPECT_EQ(stencil.source, GPR_HTST_SOURCE_STENCIL);
    // The session's saddle is not the uncertified search's saddle. The
    // stencil has to match a measured Hessian at the geometry it reports.
    std::vector<double> certified(9);
    ASSERT_EQ(
        gpr_neb_result_image_positions(
            neb, gpr_neb_result_max_energy_image(neb), certified.data(), 9),
        GPR_SUCCESS);
    gpr_htst_half_t at_certified = freshHalf();
    gpr_htst_options_t measured_here = withMode(GPR_HTST_MEASURED);
    const int calls_before = oracle.calls;
    ASSERT_EQ(gpr_htst_half(nullptr, countedOracle, &oracle, &measured_here,
                            nullptr, 0, certified.data(), 9, stencil.kind,
                            nullptr, nullptr, &at_certified),
              GPR_SUCCESS);
    oracle.calls = calls_before;
    EXPECT_EQ(at_certified.status, GPR_HTST_OK);
    EXPECT_NEAR(stencil.ln_sum, at_certified.ln_sum, 5e-3);
    EXPECT_EQ(stencil.oracle_calls, 0);
    EXPECT_EQ(stencil.converged, 1);
    EXPECT_EQ(stencil.ln_sum_std, 0.0);
    for (int i = 0; i < 3; ++i)
        EXPECT_EQ(flags[static_cast<std::size_t>(i)], 1);
    gpr_neb_result_destroy(neb);

    // Disabled prefactors leave nothing to read.
    gpr_htst_options_t off = gpr_htst_options_defaults();
    off.enabled = 0;
    ASSERT_EQ(gpr_request_prefactor(&off, nullptr, 0), GPR_SUCCESS);
    neb = gpr_neb_search_gp(countedOracle, &oracle, atoms, nullptr,
                            reactant.data(), product.data(), 9, 5, &config);
    ASSERT_NE(neb, nullptr);
    gpr_htst_half_t half = freshHalf();
    EXPECT_EQ(gpr_neb_result_prefactor(neb, GPR_HTST_REACTANT, &half, nullptr,
                                       nullptr, 0),
              GPR_ERR_UNSUPPORTED);
    EXPECT_EQ(
        gpr_search_prefactor(GPR_HTST_REACTANT, &half, nullptr, nullptr, 0),
        GPR_ERR_UNSUPPORTED);
    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);
    gpr_neb_result_destroy(neb);
    gpr_atoms_destroy(atoms);
}

void harmonicBowl(int n_coords, const double* x, double* energy,
                  double* gradient, void* /*user_data*/)
{
    double e = 0.0;
    for (int i = 0; i < n_coords; ++i) {
        e += 0.5 * x[i] * x[i];
        gradient[i] = x[i];
    }
    *energy = e;
}

void expectRequestedHalves(gpr_neb_t neb, int n_coords)
{
    const int kinds[3] = {GPR_HTST_MINIMUM, GPR_HTST_SADDLE, GPR_HTST_MINIMUM};
    for (int point = 0; point < 3; ++point) {
        gpr_htst_half_t half = freshHalf();
        ASSERT_EQ(
            gpr_neb_result_prefactor(neb, point, &half, nullptr, nullptr, 0),
            GPR_SUCCESS)
            << point << " " << gpr_last_error();
        EXPECT_EQ(half.n_coords, n_coords);
        EXPECT_EQ(half.kind, kinds[point]);
        EXPECT_EQ(half.source, GPR_HTST_SOURCE_SURROGATE);
        EXPECT_TRUE(std::isfinite(half.ln_sum));
        EXPECT_TRUE(half.status == GPR_HTST_OK ||
                    half.status == GPR_HTST_NOT_CONVERGED ||
                    half.status == GPR_HTST_WRONG_INDEX ||
                    half.status == GPR_HTST_UNAVAILABLE);
        gpr_htst_half_t same = freshHalf();
        ASSERT_EQ(gpr_search_prefactor(point, &same, nullptr, nullptr, 0),
                  GPR_SUCCESS);
        EXPECT_EQ(same.n_coords, half.n_coords);
        EXPECT_EQ(same.kind, half.kind);
        EXPECT_EQ(same.status, half.status);
        EXPECT_EQ(same.ln_sum, half.ln_sum);
    }
}

// A free atom has no vibrational complement. The surrogate half must store
// that spectrum as Unavailable. Reducing the empty eigenvalue vector is
// undefined and aborts before this outcome is stored.
TEST(CapiHarmonicPrefactor, OneAtomSearchStoresEmptyVibrationalComplement)
{
    const double one_a[3] = {0.3, 0.0, 0.0};
    const double one_b[3] = {-0.2, 0.0, 0.0};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.verbose = 0;
    config.max_outer_iter = 1;
    config.conv_tol = 1.0;
    gpr_local_band_config_t local = gpr_local_band_config_defaults();
    local.initial_sweep = 0;
    local.inner_max = 1;
    local.refit_iters = 0;
    local.window = 4;
    local.phase = 0;

    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);
    gpr_neb_t path =
        gpr_neb_search_local(harmonicBowl, nullptr, nullptr, nullptr, one_a,
                             one_b, 3, 1, &config, &local);
    ASSERT_NE(path, nullptr) << gpr_last_error();
    gpr_htst_half_t empty = freshHalf();
    ASSERT_EQ(gpr_neb_result_prefactor(path, GPR_HTST_REACTANT, &empty, nullptr,
                                       nullptr, 0),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(empty.status, GPR_HTST_UNAVAILABLE);
    EXPECT_EQ(empty.n_coords, 3);
    EXPECT_EQ(empty.n_modes, 0);
    EXPECT_EQ(empty.n_projected, 3);
    EXPECT_NE(std::string(gpr_last_error()).find("no vibrational modes"),
              std::string::npos)
        << gpr_last_error();
    gpr_neb_result_destroy(path);
}

TEST(CapiHarmonicPrefactor, LocalAndPeriodicNebReportRequestedHalves)
{
    const double reactant[9] = {0.20, 0.00, 0.00, 0.00, 0.10,
                                0.00, 0.00, 0.00, 0.05};
    const double product[9] = {-0.15, 0.00, 0.00, 0.00, -0.10,
                               0.00,  0.00, 0.00, -0.04};
    const double box[9] = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.verbose = 0;
    config.max_outer_iter = 1;
    config.conv_tol = 1.0;
    gpr_local_band_config_t local = gpr_local_band_config_defaults();
    local.initial_sweep = 0;
    local.inner_max = 1;
    local.refit_iters = 0;
    local.window = 4;
    local.phase = 0;

    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);
    gpr_neb_t path =
        gpr_neb_search_local(harmonicBowl, nullptr, nullptr, nullptr, reactant,
                             product, 9, 1, &config, &local);
    ASSERT_NE(path, nullptr) << gpr_last_error();
    ASSERT_NO_FATAL_FAILURE(expectRequestedHalves(path, 9));
    gpr_neb_result_destroy(path);

    gpr_periodic_band_config_t periodic = gpr_periodic_band_config_defaults();
    periodic.fmax = 10.0;
    periodic.steps = 1;
    periodic.verbose = 0;
    periodic.climb = 1;
    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);
    path = gpr_neb_search_periodic(harmonicBowl, nullptr, nullptr, box,
                                   reactant, product, 9, 3, &periodic, &local);
    ASSERT_NE(path, nullptr) << gpr_last_error();
    ASSERT_NO_FATAL_FAILURE(expectRequestedHalves(path, 9));
    gpr_neb_result_destroy(path);

    // One atom has no vibrational complement. The opted-in search still
    // stores that outcome instead of dropping the request.
    const double one_a[3] = {0.3, 0.0, 0.0};
    const double one_b[3] = {-0.2, 0.0, 0.0};
    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);
    path = gpr_neb_search_local(harmonicBowl, nullptr, nullptr, nullptr, one_a,
                                one_b, 3, 1, &config, &local);
    ASSERT_NE(path, nullptr) << gpr_last_error();
    gpr_htst_half_t empty = freshHalf();
    ASSERT_EQ(gpr_neb_result_prefactor(path, GPR_HTST_REACTANT, &empty, nullptr,
                                       nullptr, 0),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(empty.status, GPR_HTST_UNAVAILABLE);
    EXPECT_EQ(empty.n_coords, 3);
    EXPECT_EQ(empty.n_modes, 0);
    gpr_neb_result_destroy(path);

    gpr_htst_options_t off = gpr_htst_options_defaults();
    off.enabled = 0;
    ASSERT_EQ(gpr_request_prefactor(&off, nullptr, 0), GPR_SUCCESS);
    path = gpr_neb_search_local(harmonicBowl, nullptr, nullptr, nullptr,
                                reactant, product, 9, 1, &config, &local);
    ASSERT_NE(path, nullptr) << gpr_last_error();
    gpr_htst_half_t absent = freshHalf();
    EXPECT_EQ(gpr_neb_result_prefactor(path, GPR_HTST_REACTANT, &absent,
                                       nullptr, nullptr, 0),
              GPR_ERR_UNSUPPORTED);
    gpr_neb_result_destroy(path);
}

// ------------------------------------------------- condition_fixed + Hessian

class RgpotTriatomicSurface {
public:
    explicit RgpotTriatomicSurface(Triatomic t) : t_(t) { }
    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions,
        const std::vector<int>& /*atmtypes*/,
        const std::array<std::array<double, 3>, 3>& /*cell*/) const
    {
        double x[9];
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c)
                x[3 * a + c] =
                    positions(static_cast<size_t>(a), static_cast<size_t>(c));
        double e = 0.0, g[9] = {};
        triatomicEnergy(t_, x, e, g);
        rgpot::types::AtomMatrix forces(3, 3);
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c)
                forces(static_cast<size_t>(a), static_cast<size_t>(c)) =
                    -g[3 * a + c];
        return {e, forces, 0.0};
    }

private:
    Triatomic t_;
};

Eigen::Matrix3d sympyMullerBrownInternalHessian(const double* q)
{
    constexpr double A[] = {-200.0, -100.0, -170.0, 15.0};
    constexpr double AA[] = {-1.0, -1.0, -6.5, 0.7};
    constexpr double B[] = {0.0, 0.0, 11.0, 0.6};
    constexpr double CC[] = {-10.0, -10.0, -6.5, 0.7};
    constexpr double X0[] = {1.0, 0.0, -0.5, -1.0};
    constexpr double Y0[] = {0.0, 0.5, 1.5, 1.0};
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    H(2, 2) = 100.0;
    for (int k = 0; k < 4; ++k) {
        const double dx = q[0] - X0[k], dy = q[1] - Y0[k];
        const double ex = AA[k] * dx * dx + B[k] * dx * dy + CC[k] * dy * dy;
        const double term = A[k] * std::exp(ex);
        const double gx = 2.0 * AA[k] * dx + B[k] * dy;
        const double gy = B[k] * dx + 2.0 * CC[k] * dy;
        H(0, 0) += term * (gx * gx + 2.0 * AA[k]);
        H(0, 1) += term * (gx * gy + B[k]);
        H(1, 0) += term * (gx * gy + B[k]);
        H(1, 1) += term * (gy * gy + 2.0 * CC[k]);
    }
    return H;
}

Eigen::Matrix<double, 9, 9, Eigen::RowMajor> exactStationaryTriatomicHessian(
    const double* x, const Eigen::Matrix3d& H_internal)
{
    const Eigen::Matrix<double, 3, 9> J = distanceJacobian(x);
    return J.transpose() * H_internal * J;
}

void exactTriatomicHvp(int n_coords, const double* /*positions*/,
                       const double* vector, double* hv_out, void* user_data)
{
    const auto* H =
        static_cast<const Eigen::Matrix<double, 9, 9, Eigen::RowMajor>*>(
            user_data);
    Eigen::Map<Eigen::VectorXd>(hv_out, n_coords) =
        (*H) * Eigen::Map<const Eigen::VectorXd>(vector, n_coords);
}

TEST(CapiHarmonicPrefactor,
     ConditionFixedWithExactHessianOrHvpOnMullerBrownRgpotAndEckart)
{
    // 1. Eckart saddle: exact SymPy Hessian is J^T diag(-2 V0 / a^2, k, k) J.
    const Triatomic eckart{eckartInternal, kEckartOffset};
    Counted eckart_oracle;
    eckart_oracle.triatomic = &eckart;
    const double q0[3] = {0.0, 0.0, 0.0};
    const auto x_eckart = triatomic(kEckartOffset, q0);
    Model m_eckart_h, m_eckart_hvp;
    ASSERT_NO_FATAL_FAILURE(train(m_eckart_h, 3, eckart_oracle,
                                  triatomicGrid(kEckartOffset, q0, 0.08)));
    ASSERT_NO_FATAL_FAILURE(train(m_eckart_hvp, 3, eckart_oracle,
                                  triatomicGrid(kEckartOffset, q0, 0.08)));

    Eigen::Matrix3d H_eckart_int = Eigen::Matrix3d::Zero();
    H_eckart_int(0, 0) = -2.0 * kEckartV0 / (kEckartA * kEckartA);
    H_eckart_int(1, 1) = kEckartK;
    H_eckart_int(2, 2) = kEckartK;
    const auto H_eckart =
        exactStationaryTriatomicHessian(x_eckart.data(), H_eckart_int);

    double e0 = 0.0, g0[9] = {};
    triatomicEnergy(eckart, x_eckart.data(), e0, g0);
    double eq = 0.0, gq[9] = {}, veq = 0.0, vgq[9] = {};
    gpr_derivative_report_t drep{};
    drep.struct_size = sizeof drep;
    ASSERT_EQ(gpr_model_condition_fixed_hessian_checked(
                  m_eckart_h.model, nullptr, x_eckart.data(), 9, &e0, 1, g0, 9,
                  1, H_eckart.data(), 81, nullptr, nullptr, x_eckart.data(), 9,
                  1, 9, &eq, 1, gq, 9, &veq, 1, vgq, 9, &drep),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(gpr_model_condition_fixed_hessian(
                  m_eckart_hvp.model, nullptr, x_eckart.data(), &e0, g0, 1,
                  nullptr, exactTriatomicHvp,
                  const_cast<void*>(static_cast<const void*>(&H_eckart)),
                  x_eckart.data(), 1, 9, &eq, gq, &veq, vgq, &drep),
              GPR_SUCCESS)
        << gpr_last_error();

    gpr_htst_half_t exact_eckart = freshHalf(), cond_eckart_h = freshHalf(),
                    cond_eckart_hvp = freshHalf(),
                    cond_eckart_surr = freshHalf();
    double freq_exact[9] = {}, freq_h[9] = {}, freq_hvp[9] = {};
    int flags_h[9] = {};
    ASSERT_EQ(gpr_htst_half_from_hessian(nullptr, nullptr, 0, H_eckart.data(),
                                         x_eckart.data(), 9, GPR_HTST_SADDLE,
                                         freq_exact, &exact_eckart),
              GPR_SUCCESS);
    eckart_oracle.calls = 0;
    ASSERT_EQ(gpr_htst_half(m_eckart_h.model, countedOracle, &eckart_oracle,
                            nullptr, nullptr, 0, x_eckart.data(), 9,
                            GPR_HTST_SADDLE, freq_h, flags_h, &cond_eckart_h),
              GPR_SUCCESS);
    EXPECT_EQ(eckart_oracle.calls, 0);
    EXPECT_EQ(cond_eckart_h.source, GPR_HTST_SOURCE_CONDITIONED);
    EXPECT_EQ(cond_eckart_h.oracle_calls, 0);
    EXPECT_EQ(cond_eckart_h.ln_sum_std, 0.0);
    EXPECT_NEAR(cond_eckart_h.ln_sum, exact_eckart.ln_sum, 1e-14);
    EXPECT_NEAR(cond_eckart_h.imaginary_frequency,
                exact_eckart.imaginary_frequency, 1e-14);
    for (int i = 0; i < 9; ++i)
        EXPECT_NEAR(freq_h[i], freq_exact[i], 1e-14);

    // Works without an oracle callback in default REFINED mode and SURROGATE
    // mode.
    ASSERT_EQ(gpr_htst_half(m_eckart_hvp.model, nullptr, nullptr, nullptr,
                            nullptr, 0, x_eckart.data(), 9, GPR_HTST_SADDLE,
                            freq_hvp, nullptr, &cond_eckart_hvp),
              GPR_SUCCESS);
    EXPECT_EQ(cond_eckart_hvp.source, GPR_HTST_SOURCE_CONDITIONED);
    EXPECT_NEAR(cond_eckart_hvp.ln_sum, exact_eckart.ln_sum, 1e-14);
    // The recorded physical Hessian is not a noise cache.
    ASSERT_EQ(gpr_model_set_sigma2(m_eckart_hvp.model, 2e-3), GPR_SUCCESS)
        << gpr_last_error();
    gpr_htst_half_t after_noise = freshHalf();
    ASSERT_EQ(gpr_htst_half(m_eckart_hvp.model, nullptr, nullptr, nullptr,
                            nullptr, 0, x_eckart.data(), 9, GPR_HTST_SADDLE,
                            nullptr, nullptr, &after_noise),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(after_noise.source, GPR_HTST_SOURCE_CONDITIONED);
    EXPECT_NEAR(after_noise.ln_sum, exact_eckart.ln_sum, 1e-14);
    gpr_htst_options_t surr_opt = withMode(GPR_HTST_SURROGATE);
    ASSERT_EQ(gpr_htst_half(m_eckart_hvp.model, nullptr, nullptr, &surr_opt,
                            nullptr, 0, x_eckart.data(), 9, GPR_HTST_SADDLE,
                            nullptr, nullptr, &cond_eckart_surr),
              GPR_SUCCESS);
    EXPECT_EQ(cond_eckart_surr.source, GPR_HTST_SOURCE_CONDITIONED);
    EXPECT_NEAR(cond_eckart_surr.ln_sum, exact_eckart.ln_sum, 1e-14);

    // 2. Muller-Brown via rgpot PotentialWrapper::from_rgpot at minimum and
    // saddle.
    const Triatomic mb{mullerBrownInternal, kMbOffset};
    pot::PotentialWrapper mb_rgpot = pot::PotentialWrapper::from_rgpot(
        std::make_shared<RgpotTriatomicSurface>(mb));
    Counted mb_oracle;
    mb_oracle.triatomic = &mb;
    const auto x_min = triatomic(kMbOffset, kMbMinimum);
    const auto x_sad = triatomic(kMbOffset, kMbSaddle);
    Model m_mb_min, m_mb_sad;
    ASSERT_NO_FATAL_FAILURE(train(m_mb_min, 3, mb_oracle,
                                  triatomicGrid(kMbOffset, kMbMinimum, 0.06)));
    ASSERT_NO_FATAL_FAILURE(train(m_mb_sad, 3, mb_oracle,
                                  triatomicGrid(kMbOffset, kMbSaddle, 0.06)));

    const int z3[3] = {1, 1, 1};
    const double box9[9] = {20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0};
    double e_min = 0.0, f_min[9] = {}, g_min[9] = {};
    double e_sad = 0.0, f_sad[9] = {}, g_sad[9] = {};
    mb_rgpot.force(3, x_min.data(), z3, f_min, &e_min, nullptr, box9);
    mb_rgpot.force(3, x_sad.data(), z3, f_sad, &e_sad, nullptr, box9);
    for (int i = 0; i < 9; ++i) {
        g_min[i] = -f_min[i];
        g_sad[i] = -f_sad[i];
    }

    const auto H_mb_min = exactStationaryTriatomicHessian(
        x_min.data(), sympyMullerBrownInternalHessian(kMbMinimum));
    const auto H_mb_sad = exactStationaryTriatomicHessian(
        x_sad.data(), sympyMullerBrownInternalHessian(kMbSaddle));

    ASSERT_EQ(gpr_model_condition_fixed_hessian(
                  m_mb_min.model, nullptr, x_min.data(), &e_min, g_min, 1,
                  H_mb_min.data(), nullptr, nullptr, x_min.data(), 1, 9, &eq,
                  gq, &veq, vgq, &drep),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_model_condition_fixed_hessian(
                  m_mb_sad.model, nullptr, x_sad.data(), &e_sad, g_sad, 1,
                  nullptr, exactTriatomicHvp,
                  const_cast<void*>(static_cast<const void*>(&H_mb_sad)),
                  x_sad.data(), 1, 9, &eq, gq, &veq, vgq, &drep),
              GPR_SUCCESS);

    gpr_htst_half_t half_min = freshHalf(), half_sad = freshHalf(),
                    ref_min = freshHalf(), ref_sad = freshHalf();
    ASSERT_EQ(gpr_htst_half(m_mb_min.model, nullptr, nullptr, nullptr, nullptr,
                            0, x_min.data(), 9, GPR_HTST_MINIMUM, nullptr,
                            nullptr, &half_min),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_htst_half(m_mb_sad.model, nullptr, nullptr, nullptr, nullptr,
                            0, x_sad.data(), 9, GPR_HTST_SADDLE, nullptr,
                            nullptr, &half_sad),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_htst_half_from_hessian(nullptr, nullptr, 0, H_mb_min.data(),
                                         x_min.data(), 9, GPR_HTST_MINIMUM,
                                         nullptr, &ref_min),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_htst_half_from_hessian(nullptr, nullptr, 0, H_mb_sad.data(),
                                         x_sad.data(), 9, GPR_HTST_SADDLE,
                                         nullptr, &ref_sad),
              GPR_SUCCESS);

    double ln_nu = 0.0, ln_nu_std = -1.0, ref_ln_nu = 0.0, ref_std = -1.0;
    ASSERT_EQ(gpr_htst_ln_prefactor(&half_min, &half_sad, &ln_nu, &ln_nu_std),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_htst_ln_prefactor(&ref_min, &ref_sad, &ref_ln_nu, &ref_std),
              GPR_SUCCESS);
    EXPECT_NEAR(ln_nu, ref_ln_nu, 1e-14);
    EXPECT_EQ(ln_nu_std, 0.0);
}

TEST(CapiHarmonicPrefactor, ZeroEigenvalueIsSingularNotASaddleMode)
{
    gpr_htst_options_t options = gpr_htst_options_defaults();
    options.project_translation = 0;
    options.project_rotation = 0;
    const double x[3] = {0.2, -0.1, 0.4};
    const double zero_h[9] = {0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    double frequencies[3];
    gpr_htst_half_t half = freshHalf();
    ASSERT_EQ(gpr_htst_half_from_hessian(&options, nullptr, 0, zero_h, x, 3,
                                         GPR_HTST_SADDLE, frequencies, &half),
              GPR_SUCCESS);
    EXPECT_EQ(half.status, GPR_HTST_WRONG_INDEX);
    EXPECT_EQ(half.n_negative, 0);
    EXPECT_EQ(half.n_modes, 2);
    EXPECT_EQ(half.imaginary_frequency, 0.0);
    EXPECT_EQ(frequencies[0], 0.0);
    EXPECT_FALSE(std::signbit(frequencies[0]));

    const double singular_h[9] = {0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 5.0};
    gpr_htst_half_t other = freshHalf();
    ASSERT_EQ(gpr_htst_half_from_hessian(&options, nullptr, 0, singular_h, x, 3,
                                         GPR_HTST_SADDLE, nullptr, &other),
              GPR_SUCCESS);
    EXPECT_EQ(other.status, GPR_HTST_WRONG_INDEX);
    EXPECT_EQ(other.n_negative, 0);
}

TEST(CapiHarmonicPrefactor, ModelErrorsPrecedeTheOracleRequirement)
{
    const double x[3] = {0.1, 0.2, 0.3};
    gpr_htst_half_t half = freshHalf();
    gpr_htst_options_t refined = gpr_htst_options_defaults();
    EXPECT_EQ(gpr_htst_half(nullptr, nullptr, nullptr, &refined, nullptr, 0, x,
                            3, GPR_HTST_MINIMUM, nullptr, nullptr, &half),
              GPR_ERR_NULL_HANDLE);

    Model m;
    m.atoms = gpr_atoms_create_simple(1);
    gpr_model_config_t config = gpr_model_config_defaults();
    m.model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_EQ(gpr_model_init(m.model, &config, m.atoms), GPR_SUCCESS);
    EXPECT_EQ(gpr_htst_half(m.model, nullptr, nullptr, &refined, nullptr, 0, x,
                            3, GPR_HTST_MINIMUM, nullptr, nullptr, &half),
              GPR_ERR_NOT_TRAINED);

    gpr_htst_options_t measured = withMode(GPR_HTST_MEASURED);
    EXPECT_EQ(gpr_htst_half(nullptr, nullptr, nullptr, &measured, nullptr, 0, x,
                            3, GPR_HTST_MINIMUM, nullptr, nullptr, &half),
              GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("needs an oracle"),
              std::string::npos);
}

TEST(CapiHarmonicPrefactor, CheckedDerivativeExtentsRejectOverflow)
{
    const int big = 1 << 21;
    EXPECT_EQ(gpr_model_mean_hessian_batch_checked(nullptr, nullptr, nullptr, 0,
                                                   big, big, nullptr, 0,
                                                   nullptr, 0, nullptr),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_mean_hessian_action_batch_checked(
                  nullptr, nullptr, nullptr, 0, big, big, nullptr, 0, big,
                  nullptr, 0, nullptr),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_hessian_trace_variance_checked(
                  nullptr, nullptr, nullptr, 0, big, big, nullptr, 0, nullptr,
                  0, nullptr),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_hessian_bilinear_covariance_checked(
                  nullptr, nullptr, nullptr, 0, 1, 1, nullptr, 0, 100000,
                  nullptr, 0, 100000, nullptr, 0, nullptr),
              GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("extent overflows"),
              std::string::npos);
}

TEST(CapiHarmonicPrefactor, FrozenAndPeriodicGeometrySkipTheRightMotions)
{
    const Eigen::MatrixXd moving = Eigen::MatrixXd::Identity(3, 3);
    const Eigen::VectorXd x = Eigen::Vector3d(0.2, -0.1, 0.4);
    gpr::AtomsConfiguration anchored;
    anchored.is_frozen.resize(1, 2);
    anchored.is_frozen(0, 0) = MOVING_ATOM;
    anchored.is_frozen(0, 1) = FROZEN_ATOM;
    gpr::htst::EvaluationRecord record;
    gpr::InputParameters params = gpr::htst::searchParameters();
    const gpr::htst::SearchRequest request = gpr::htst::searchRequest();
    const gpr::htst::Half frozen =
        gpr::htst::searchHalf(record, x, gpr::htst::Kind::Minimum, params,
                              anchored, {}, request, &moving);
    EXPECT_EQ(frozen.n_projected, 0);
    EXPECT_EQ(frozen.n_modes, 3);
    EXPECT_EQ(frozen.status, gpr::htst::Status::Ok);

    Eigen::MatrixXd periodic_h = Eigen::MatrixXd::Identity(6, 6);
    Eigen::VectorXd periodic_x(6);
    periodic_x << 0.0, 0.0, 0.0, 1.0, 0.2, 0.3;
    gpr::AtomsConfiguration periodic;
    periodic.cell[0] = periodic.cell[4] = periodic.cell[8] = 10.0;
    const gpr::htst::Half lattice =
        gpr::htst::searchHalf(record, periodic_x, gpr::htst::Kind::Minimum,
                              params, periodic, {}, request, &periodic_h);
    EXPECT_EQ(lattice.n_projected, 3);
    EXPECT_EQ(lattice.n_modes, 3);
    EXPECT_EQ(lattice.status, gpr::htst::Status::Ok);

    // Direct surrogate/refined calls on a model with anchored, periodic, and
    // atomic_masses configurations obey the same geometry and mass rules.
    const Triatomic mb{mullerBrownInternal, kMbOffset};
    Counted mb_oracle;
    mb_oracle.triatomic = &mb;
    const auto x_min = triatomic(kMbOffset, kMbMinimum);
    const auto grid = triatomicGrid(kMbOffset, kMbMinimum, 0.06);
    gpr::Observation obs;
    obs.R.resize(static_cast<Eigen::Index>(grid.size()), 9);
    obs.E.resize(static_cast<Eigen::Index>(grid.size()), 1);
    obs.G.resize(static_cast<Eigen::Index>(grid.size()), 9);
    for (std::size_t r = 0; r < grid.size(); ++r) {
        double e = 0.0;
        std::vector<double> g(9);
        countedOracle(9, grid[r].data(), &e, g.data(), &mb_oracle);
        obs.R.row(static_cast<Eigen::Index>(r)) =
            Eigen::Map<const Eigen::RowVectorXd>(grid[r].data(), 9);
        obs.E(static_cast<Eigen::Index>(r), 0) = e;
        obs.G.row(static_cast<Eigen::Index>(r)) =
            Eigen::Map<const Eigen::RowVectorXd>(g.data(), 9);
    }
    const Eigen::VectorXd xv =
        Eigen::Map<const Eigen::VectorXd>(x_min.data(), 9);
    auto make_atoms = []() {
        gpr::AtomsConfiguration cfg;
        cfg.n_pt = 1;
        cfg.pairtype.resize(1, 1);
        cfg.pairtype.setZero();
        cfg.atoms_mov.type.resize(1, 3);
        cfg.atoms_mov.type.setZero();
        cfg.is_frozen.resize(1, 3);
        cfg.is_frozen.setConstant(MOVING_ATOM);
        cfg.atomicNrs.resize(1, 3);
        cfg.atomicNrs.setOnes();
        cfg.id.resize(1, 3);
        cfg.id << 0, 1, 2;
        return cfg;
    };

    // 1. Periodic cell on model: surrogate and refined project 3 translations
    //    only (n_projected == 3, not 6).
    gpr::AtomsConfiguration periodic_cfg = make_atoms();
    periodic_cfg.cell[0] = periodic_cfg.cell[4] = periodic_cfg.cell[8] = 20.0;
    gpr::GaussianProcessRegression gp_per;
    gp_per.initialize(params, periodic_cfg);
    gp_per.setUseZBLPriorMean(false);
    gp_per.setUseFFPriorMean(false);
    gp_per.setHyperparameters(obs, periodic_cfg);
    gp_per.optimize(obs);
    gp_per.setConditionedHessian(xv, Eigen::MatrixXd::Identity(9, 9));
    const gpr::htst::Half surr_per = gpr::htst::surrogate(
        gp_per, xv, gpr::htst::Kind::Minimum, gpr::htst::Options{});
    EXPECT_EQ(surr_per.n_projected, 3);
    EXPECT_EQ(surr_per.n_modes, 6);

    // 2. Anchored frozen atom on model: surrogate projects 0 modes
    //    (n_projected == 0).
    gpr::AtomsConfiguration anchored_cfg = make_atoms();
    anchored_cfg.atoms_froz_inactive.positions.resize(1, 3);
    anchored_cfg.atoms_froz_inactive.positions << 10.0, 10.0, 10.0;
    gpr::GaussianProcessRegression gp_anc;
    gp_anc.initialize(params, anchored_cfg);
    gp_anc.setUseZBLPriorMean(false);
    gp_anc.setUseFFPriorMean(false);
    gp_anc.setHyperparameters(obs, anchored_cfg);
    gp_anc.optimize(obs);
    gp_anc.setConditionedHessian(xv, Eigen::MatrixXd::Identity(9, 9));
    const gpr::htst::Half surr_anc = gpr::htst::surrogate(
        gp_anc, xv, gpr::htst::Kind::Minimum, gpr::htst::Options{});
    EXPECT_EQ(surr_anc.n_projected, 0);
    EXPECT_EQ(surr_anc.n_modes, 9);

    // 3. Moving atomic_masses on model: used when options.masses is empty, and
    //    invalid atomic_masses is rejected rather than silently falling back
    //    to unit masses.
    gpr::AtomsConfiguration mass_cfg = make_atoms();
    mass_cfg.atomic_masses.resize(3);
    mass_cfg.atomic_masses << 2.0, 4.0, 8.0;
    gpr::GaussianProcessRegression gp_mass;
    gp_mass.initialize(params, mass_cfg);
    gp_mass.setUseZBLPriorMean(false);
    gp_mass.setUseFFPriorMean(false);
    gp_mass.setHyperparameters(obs, mass_cfg);
    gp_mass.optimize(obs);
    const gpr::htst::Half surr_from_atoms = gpr::htst::surrogate(
        gp_mass, xv, gpr::htst::Kind::Minimum, gpr::htst::Options{});
    gpr::htst::Options explicit_mass_opts;
    explicit_mass_opts.masses = mass_cfg.atomic_masses;
    const gpr::htst::Half surr_explicit = gpr::htst::surrogate(
        gp_mass, xv, gpr::htst::Kind::Minimum, explicit_mass_opts);
    EXPECT_NEAR(surr_from_atoms.ln_sum, surr_explicit.ln_sum, 1e-14);

    gpr::AtomsConfiguration bad_mass_cfg = make_atoms();
    bad_mass_cfg.atomic_masses.resize(2);
    bad_mass_cfg.atomic_masses << 2.0, 4.0;
    gpr::GaussianProcessRegression gp_bad_mass;
    gp_bad_mass.initialize(params, bad_mass_cfg);
    gp_bad_mass.setUseZBLPriorMean(false);
    gp_bad_mass.setUseFFPriorMean(false);
    gp_bad_mass.setHyperparameters(obs, bad_mass_cfg);
    gp_bad_mass.optimize(obs);
    EXPECT_THROW(
        (void)gpr::htst::surrogate(gp_bad_mass, xv, gpr::htst::Kind::Minimum,
                                   gpr::htst::Options{}),
        std::invalid_argument);
}

TEST(CapiHarmonicPrefactor, SearchPrefactorsAreOptIn)
{
    EXPECT_FALSE(gpr::htst::SearchRequest{}.enabled);
}

TEST(CapiHarmonicPrefactor, NegativeCoordinateCountIsInvalidBeforeAnyRead)
{
    for (const int n_coords: {-1, std::numeric_limits<int>::min()}) {
        gpr_htst_half_t half = freshHalf();
        EXPECT_EQ(gpr_search_prefactor(GPR_HTST_REACTANT, &half, nullptr,
                                       nullptr, n_coords),
                  GPR_ERR_INVALID_ARG);
        EXPECT_EQ(
            gpr_search_prefactor_checked(GPR_HTST_REACTANT, &half, nullptr, 0,
                                         nullptr, 0, n_coords),
            GPR_ERR_INVALID_ARG);
        double frequency = 0.0;
        int measured = 0;
        EXPECT_EQ(
            gpr_search_prefactor_checked(GPR_HTST_REACTANT, &half, &frequency,
                                         1, &measured, 1, n_coords),
            GPR_ERR_INVALID_ARG);
    }
}

TEST(CapiHarmonicPrefactor, SearchPrefactorValidatesMassCountAndScopesRequest)
{
    Counted oracle;
    oracle.lj_atoms = 7;
    gpr_atoms_t atoms = gpr_atoms_create_simple(7);
    ASSERT_NE(atoms, nullptr);
    const auto start = pentagonalBipyramid();
    const int d = static_cast<int>(start.size());
    gpr_minimize_config_t min_cfg = gpr_minimize_config_defaults();
    min_cfg.verbose = 0;
    min_cfg.max_iter = 200;
    min_cfg.max_oracle_calls = 40;
    min_cfg.conv_tol = 1e-4;
    std::vector<double> x_out(start.size(), 0.0), g_out(start.size(), 0.0);
    double e_out = 0.0;
    int converged = 0, n_calls = 0;

    // 1. Two masses requested for a 7-atom system must
    //    be rejected with GPR_ERR_INVALID_ARG and a clear error message, not
    //    silently swallowed into an unavailable REFINED half.
    const double wrong_masses[2] = {1.0, 2.0};
    ASSERT_EQ(gpr_request_prefactor(nullptr, wrong_masses, 2), GPR_SUCCESS);
    EXPECT_EQ(
        gpr_minimize(countedOracle, &oracle, start.data(), d, atoms, &min_cfg,
                     x_out.data(), &e_out, g_out.data(), &converged, &n_calls),
        GPR_ERR_INVALID_ARG);
    EXPECT_EQ(oracle.calls, 0);
    EXPECT_NE(std::string(gpr_last_error()).find("one positive mass per atom"),
              std::string::npos)
        << gpr_last_error();

    // 2. The default is opt-in: after the rejected request is consumed, a
    //    search succeeds but deliberately publishes no prefactor.
    ASSERT_EQ(
        gpr_minimize(countedOracle, &oracle, start.data(), d, atoms, &min_cfg,
                     x_out.data(), &e_out, g_out.data(), &converged, &n_calls),
        GPR_SUCCESS)
        << gpr_last_error();
    gpr_htst_half_t half = freshHalf();
    EXPECT_EQ(
        gpr_search_prefactor(GPR_HTST_REACTANT, &half, nullptr, nullptr, 0),
        GPR_ERR_UNSUPPORTED);

    // 3. An explicit request restores the existing surrogate-half path.
    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);
    ASSERT_EQ(
        gpr_minimize(countedOracle, &oracle, start.data(), d, atoms, &min_cfg,
                     x_out.data(), &e_out, g_out.data(), &converged, &n_calls),
        GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(
        gpr_search_prefactor(GPR_HTST_REACTANT, &half, nullptr, nullptr, 0),
        GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_NE(half.status, GPR_HTST_UNAVAILABLE);
    EXPECT_EQ(half.source, GPR_HTST_SOURCE_SURROGATE);

    // 4. Same check for gpr_neb_search_gp: wrong mass count fails with
    //    GPR_ERR_INVALID_ARG and does not poison the next band search.
    const Triatomic mb{mullerBrownScaledInternal, kMbOffset};
    Counted mb_oracle;
    mb_oracle.triatomic = &mb;
    constexpr double kMbOther[3] = {-0.050010822998206, 0.466694104871972, 0.0};
    const auto reactant = triatomic(kMbOffset, kMbMinimum);
    const auto product = triatomic(kMbOffset, kMbOther);
    gpr_atoms_t atoms3 = gpr_atoms_create_simple(3);
    ASSERT_NE(atoms3, nullptr);
    gpr_neb_config_t neb_cfg = gpr_neb_config_defaults();
    neb_cfg.verbose = 0;
    ASSERT_EQ(gpr_request_prefactor(nullptr, wrong_masses, 2), GPR_SUCCESS);
    EXPECT_EQ(
        gpr_neb_search_gp(countedOracle, &mb_oracle, atoms3, nullptr,
                          reactant.data(), product.data(), 9, 5, &neb_cfg),
        nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("one positive mass per atom"),
              std::string::npos);

    // 5. An empty EvaluationRecord in SURROGATE mode reports
    // Status::Unavailable
    //    with Source::Surrogate (matching the requested mode, never Refined).
    gpr::htst::EvaluationRecord empty_record;
    gpr::htst::SearchRequest surr_req;
    surr_req.mode = gpr::htst::Mode::Surrogate;
    const Eigen::VectorXd x3 = Eigen::Vector3d(0.1, 0.2, 0.3);
    const gpr::htst::Half empty_half = gpr::htst::searchHalf(
        empty_record, x3, gpr::htst::Kind::Minimum,
        gpr::htst::searchParameters(), gpr::AtomsConfiguration{}, {}, surr_req);
    EXPECT_EQ(empty_half.status, gpr::htst::Status::Unavailable);
    EXPECT_EQ(empty_half.source, gpr::htst::Source::Surrogate);

    gpr_atoms_destroy(atoms3);
    gpr_atoms_destroy(atoms);
}

TEST(CapiHarmonicPrefactor, DiagonalUncertaintyMatchesIndependentModeReference)
{
    const Triatomic eckart{eckartInternal, kEckartOffset};
    Counted oracle;
    oracle.triatomic = &eckart;
    constexpr double kZero[3] = {0.0, 0.0, 0.0};
    Model m;
    ASSERT_NO_FATAL_FAILURE(
        train(m, 3, oracle, triatomicGrid(kEckartOffset, kZero, 0.06)));

    constexpr double q_off[3] = {0.02, 0.02, 0.02};
    const auto x = triatomic(kEckartOffset, q_off);
    double H_raw[81] = {};
    ASSERT_EQ(gpr_model_mean_hessian_batch(m.model, nullptr, x.data(), 1, 9,
                                           H_raw, nullptr, nullptr),
              GPR_SUCCESS)
        << gpr_last_error();
    const Eigen::Map<const Eigen::Matrix<double, 9, 9, Eigen::RowMajor>> H_mean(
        H_raw);

    gpr_htst_options_t surr_opts = withMode(GPR_HTST_SURROGATE);
    gpr_htst_half_t surr = freshHalf();
    ASSERT_EQ(
        gpr_htst_half(m.model, nullptr, nullptr, &surr_opts, nullptr, 0,
                      x.data(), 9, GPR_HTST_SADDLE, nullptr, nullptr, &surr),
        GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(surr.status, GPR_HTST_OK);

    // Rigid motions are projected in the vibrational complement; diagonalizing
    // the projected surrogate Hessian gives the exact open positive modes.
    const Eigen::MatrixXd basis = gpr::optim::vibrationalComplement(
        Eigen::Map<const Eigen::VectorXd>(x.data(), 9),
        Eigen::Vector3d::Ones());
    const Eigen::MatrixXd H_proj =
        basis.transpose() * (0.5 * (H_mean + H_mean.transpose())) * basis;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H_proj);
    Eigen::MatrixXd W = Eigen::MatrixXd::Zero(9, 9);
    double max_mode_std = 0.0;
    double diagonal_total_var = 0.0;
    for (Eigen::Index i = 0; i < basis.cols(); ++i) {
        const double lam = es.eigenvalues()(i);
        if (lam <= 1e-8) continue;
        const Eigen::VectorXd v = basis * es.eigenvectors().col(i);
        const Eigen::MatrixXd W_i = (0.5 / lam) * (v * v.transpose());
        double var_i = 0.0;
        ASSERT_EQ(
            gpr_model_hessian_trace_variance(m.model, nullptr, x.data(), 1, 9,
                                             W_i.data(), &var_i, nullptr),
            GPR_SUCCESS)
            << gpr_last_error();
        diagonal_total_var += var_i;
        max_mode_std = std::max(max_mode_std, std::sqrt(std::max(var_i, 0.0)));
        W += W_i;
    }
    double total_var = 0.0;
    ASSERT_EQ(gpr_model_hessian_trace_variance(m.model, nullptr, x.data(), 1, 9,
                                               W.data(), &total_var, nullptr),
              GPR_SUCCESS)
        << gpr_last_error();
    // ln_sum_std is the diagonal sum. The full trace of the same weights is
    // a different functional, so the two must differ by more than 1e-8 of
    // the larger magnitude. A bitwise != would also pass a one-ulp gap.
    const double variance_gap = std::abs(total_var - diagonal_total_var);
    const double variance_scale =
        std::max(std::abs(total_var), std::abs(diagonal_total_var));
    EXPECT_GT(variance_gap, 1e-8 * variance_scale);
    EXPECT_NEAR(surr.ln_sum_std, std::sqrt(std::max(diagonal_total_var, 0.0)),
                1e-10);
    EXPECT_GT(surr.ln_sum_std, max_mode_std * 1.1);

    gpr_htst_options_t mid_opts = withMode(GPR_HTST_SURROGATE);
    mid_opts.tolerance = 0.5 * (max_mode_std + surr.ln_sum_std);
    gpr_htst_half_t mid = freshHalf();
    ASSERT_EQ(
        gpr_htst_half(m.model, nullptr, nullptr, &mid_opts, nullptr, 0,
                      x.data(), 9, GPR_HTST_SADDLE, nullptr, nullptr, &mid),
        GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(mid.converged, 0);
}

TEST(CapiHarmonicPrefactor, UncertaintyIsInvariantUnderAUniformMassScale)
{
    // A uniform mass scale m divides every eigenvalue by m and every mode
    // direction by sqrt(m), so sqrt(var_i) / (2 lambda_i) is unchanged.
    // At m = 1e200 the fourth power of the direction norm underflows and at
    // m = 1e-200 it overflows unless the spread is formed in log space.
    const Triatomic eckart{eckartInternal, kEckartOffset};
    Counted oracle;
    oracle.triatomic = &eckart;
    constexpr double kZero[3] = {0.0, 0.0, 0.0};
    Model m;
    ASSERT_NO_FATAL_FAILURE(
        train(m, 3, oracle, triatomicGrid(kEckartOffset, kZero, 0.06)));
    constexpr double q_off[3] = {0.02, 0.02, 0.02};
    const auto x = triatomic(kEckartOffset, q_off);
    gpr_htst_options_t options = withMode(GPR_HTST_SURROGATE);
    const auto surrogate = [&](double mass) {
        const double masses[3] = {mass, mass, mass};
        gpr_htst_half_t half = freshHalf();
        EXPECT_EQ(gpr_htst_half(m.model, nullptr, nullptr, &options, masses, 3,
                                x.data(), 9, GPR_HTST_SADDLE, nullptr, nullptr,
                                &half),
                  GPR_SUCCESS)
            << gpr_last_error();
        return half;
    };
    const gpr_htst_half_t unit = surrogate(1.0);
    ASSERT_EQ(unit.status, GPR_HTST_OK);
    ASSERT_GT(unit.ln_sum_std, 0.0);
    for (const double mass: {1e200, 1e-200}) {
        const gpr_htst_half_t scaled = surrogate(mass);
        ASSERT_EQ(scaled.status, GPR_HTST_OK) << mass;
        EXPECT_EQ(scaled.n_modes, unit.n_modes) << mass;
        EXPECT_NEAR(scaled.ln_sum_std, unit.ln_sum_std, 1e-9 * unit.ln_sum_std)
            << mass;
        EXPECT_NEAR(scaled.ln_sum,
                    unit.ln_sum - 0.5 * unit.n_modes * std::log(mass),
                    1e-9 * std::abs(unit.n_modes * std::log(mass)))
            << mass;
    }
}

TEST(CapiHarmonicPrefactor, SoftPositiveModeAndAbsoluteHzUnits)
{
    gpr_htst_options_t no_proj = gpr_htst_options_defaults();
    no_proj.project_translation = 0;
    no_proj.project_rotation = 0;

    const double x1[3] = {0.0, 0.0, 0.0};
    double H_soft[9] = {1e-9, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    gpr_htst_half_t soft = freshHalf();
    ASSERT_EQ(gpr_htst_half_from_hessian(&no_proj, nullptr, 0, H_soft, x1, 3,
                                         GPR_HTST_MINIMUM, nullptr, &soft),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(soft.status, GPR_HTST_OK);
    EXPECT_EQ(soft.n_modes, 3);
    EXPECT_EQ(soft.n_negative, 0);

    double H_zero[9] = {0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    gpr_htst_half_t zero_mode = freshHalf();
    ASSERT_EQ(gpr_htst_half_from_hessian(&no_proj, nullptr, 0, H_zero, x1, 3,
                                         GPR_HTST_MINIMUM, nullptr, &zero_mode),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(zero_mode.status, GPR_HTST_WRONG_INDEX);
    EXPECT_EQ(zero_mode.n_modes, 2);

    // Absolute SI Hz conversion for a diatomic harmonic stretch.
    const double k = 3.0, m1 = 1.0, m2 = 4.0, mu = m1 * m2 / (m1 + m2);
    const double x2[6] = {0.0, 0.0, 0.0, 1.5, 0.0, 0.0};
    double H2[36] = {};
    H2[0] = k;
    H2[3] = -k;
    H2[18] = -k;
    H2[21] = k;
    const double masses[2] = {m1, m2};
    gpr_htst_options_t si = gpr_htst_options_defaults();
    si.omega_scale = GPR_HTST_OMEGA_EV_ANGSTROM_AMU;
    double freqs[6] = {};
    gpr_htst_half_t diatomic = freshHalf();
    ASSERT_EQ(gpr_htst_half_from_hessian(&si, masses, 2, H2, x2, 6,
                                         GPR_HTST_MINIMUM, freqs, &diatomic),
              GPR_SUCCESS)
        << gpr_last_error();
    const double two_pi = 2.0 * std::acos(-1.0);
    const double expected_hz =
        std::sqrt(k / mu) * GPR_HTST_OMEGA_EV_ANGSTROM_AMU / two_pi;
    EXPECT_EQ(diatomic.status, GPR_HTST_OK);
    EXPECT_EQ(diatomic.n_modes, 1);
    EXPECT_NEAR(freqs[0], expected_hz, 1e-11 * expected_hz);
    EXPECT_NEAR(std::exp(diatomic.ln_sum), expected_hz, 1e-11 * expected_hz);
}

TEST(CapiHarmonicPrefactor, SearchResultPreservedWhenPostSearchPrefactorFails)
{
    struct BudgetOracle {
        Counted base;
        int fail_after = 0;
    };
    auto budget_oracle = [](int n, const double* x, double* e, double* g,
                            void* data) {
        auto* state = static_cast<BudgetOracle*>(data);
        countedOracle(n, x, e, g, &state->base);
        if (state->fail_after > 0 && state->base.calls > state->fail_after) {
            *e = std::numeric_limits<double>::quiet_NaN();
            for (int i = 0; i < n; ++i)
                g[i] = std::numeric_limits<double>::quiet_NaN();
        }
    };

    // 1. gpr_minimize preserves R_final even when post-search measured
    //    prefactor fails.
    BudgetOracle min_state;
    min_state.base.lj_atoms = 7;
    min_state.fail_after = 3;
    gpr_atoms_t atoms7 = gpr_atoms_create_simple(7);
    ASSERT_NE(atoms7, nullptr);
    const auto start = pentagonalBipyramid();
    const int d7 = static_cast<int>(start.size());
    gpr_minimize_config_t min_cfg = gpr_minimize_config_defaults();
    min_cfg.verbose = 0;
    min_cfg.max_iter = 20;
    min_cfg.max_oracle_calls = 3;
    gpr_htst_options_t measured = withMode(GPR_HTST_MEASURED);
    ASSERT_EQ(gpr_request_prefactor(&measured, nullptr, 0), GPR_SUCCESS);

    std::vector<double> r_final(start.size(), -999.0),
        g_final(start.size(), 0.0);
    double e_final = 0.0;
    int converged = 0, n_calls = 0;
    ASSERT_EQ(gpr_minimize(budget_oracle, &min_state, start.data(), d7, atoms7,
                           &min_cfg, r_final.data(), &e_final, g_final.data(),
                           &converged, &n_calls),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_LE(n_calls, 3);
    EXPECT_NE(r_final[0], -999.0);
    EXPECT_TRUE(std::isfinite(e_final));

    gpr_htst_half_t min_half = freshHalf();
    ASSERT_EQ(
        gpr_search_prefactor(GPR_HTST_REACTANT, &min_half, nullptr, nullptr, 0),
        GPR_SUCCESS);
    EXPECT_EQ(min_half.status, GPR_HTST_UNAVAILABLE);
    EXPECT_NE(std::string(gpr_last_error()).find("non-finite"),
              std::string::npos)
        << gpr_last_error();

    // 2. gpr_neb_search_gp returns a valid handle even when post-search
    //    measured prefactor fails.
    const Triatomic mb{mullerBrownScaledInternal, kMbOffset};
    constexpr double kMbOther[3] = {-0.050010822998206, 0.466694104871972, 0.0};
    const auto reactant = triatomic(kMbOffset, kMbMinimum);
    const auto product = triatomic(kMbOffset, kMbOther);
    gpr_atoms_t atoms3 = gpr_atoms_create_simple(3);
    ASSERT_NE(atoms3, nullptr);
    gpr_neb_config_t neb_cfg = gpr_neb_config_defaults();
    neb_cfg.verbose = 0;
    neb_cfg.max_outer_iter = 1;
    neb_cfg.conv_tol = 1e6;

    gpr_htst_options_t disabled = gpr_htst_options_defaults();
    disabled.enabled = 0;
    ASSERT_EQ(gpr_request_prefactor(&disabled, nullptr, 0), GPR_SUCCESS);
    BudgetOracle dry_state;
    dry_state.base.triatomic = &mb;
    gpr_neb_t dry_neb =
        gpr_neb_search_gp(budget_oracle, &dry_state, atoms3, nullptr,
                          reactant.data(), product.data(), 9, 3, &neb_cfg);
    ASSERT_NE(dry_neb, nullptr) << gpr_last_error();
    const int neb_budget = dry_state.base.calls;
    gpr_neb_result_destroy(dry_neb);

    ASSERT_EQ(gpr_request_prefactor(&measured, nullptr, 0), GPR_SUCCESS);
    BudgetOracle neb_state;
    neb_state.base.triatomic = &mb;
    neb_state.fail_after = neb_budget;
    gpr_neb_t neb =
        gpr_neb_search_gp(budget_oracle, &neb_state, atoms3, nullptr,
                          reactant.data(), product.data(), 9, 3, &neb_cfg);
    ASSERT_NE(neb, nullptr) << gpr_last_error();
    gpr_htst_half_t neb_half = freshHalf();
    ASSERT_EQ(gpr_neb_result_prefactor(neb, GPR_HTST_REACTANT, &neb_half,
                                       nullptr, nullptr, 0),
              GPR_SUCCESS);
    EXPECT_EQ(neb_half.status, GPR_HTST_UNAVAILABLE);
    EXPECT_NE(std::string(gpr_last_error()).find("non-finite"),
              std::string::npos)
        << gpr_last_error();

    gpr_neb_result_destroy(neb);
    ASSERT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);
    gpr_atoms_destroy(atoms3);
    gpr_atoms_destroy(atoms7);
}

TEST(CapiHarmonicPrefactor, StencilHessianRejectsInvalidOrSwappedPositions)
{
    const double h = 1e-3;
    Eigen::MatrixXd pos(2, 5);
    pos.col(0) << 0.1, -0.2;
    pos.col(1) << 0.1 + h, -0.2;
    pos.col(2) << 0.1 - h, -0.2;
    pos.col(3) << 0.1, -0.2 + h;
    pos.col(4) << 0.1, -0.2 - h;
    Eigen::MatrixXd grad(2, 5);
    grad.col(0) << 0.0, 0.0;
    grad.col(1) << 2.0 * h, 0.0;
    grad.col(2) << -2.0 * h, 0.0;
    grad.col(3) << 0.0, 3.0 * h;
    grad.col(4) << 0.0, -3.0 * h;

    const Eigen::MatrixXd ok = gpr::htst::stencilHessian(pos, grad, h);
    ASSERT_EQ(ok.rows(), 2);
    ASSERT_EQ(ok.cols(), 2);
    EXPECT_NEAR(ok(0, 0), 2.0, 1e-12);
    EXPECT_NEAR(ok(1, 1), 3.0, 1e-12);

    Eigen::MatrixXd swapped = pos;
    swapped.col(1) = pos.col(2);
    swapped.col(2) = pos.col(1);
    EXPECT_EQ(gpr::htst::stencilHessian(swapped, grad, h).size(), 0);

    Eigen::MatrixXd bad_pos = pos;
    bad_pos(0, 1) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(gpr::htst::stencilHessian(bad_pos, grad, h).size(), 0);
    EXPECT_EQ(gpr::htst::stencilHessian(pos, grad, 0.0).size(), 0);
    EXPECT_EQ(gpr::htst::stencilHessian(
                  pos, grad, std::numeric_limits<double>::quiet_NaN())
                  .size(),
              0);
}

// ------------------------------------------------- review follow-ups

struct LocalBandHalves {
    int status[3] = {};
    int n_modes[3] = {};
    double ln_sum[3] = {};
    double ln_sum_std[3] = {};
};

/// A one-image local band on four atoms, the last frozen, from a handle
/// that carries `handle_positions` (NULL for none). No box.
LocalBandHalves localBandWithFrozenAtom(const double* handle_positions)
{
    const double reactant[12] = {0.20, 0.00, 0.00, 0.00, 0.10, 0.00,
                                 0.00, 0.00, 0.05, 1.50, 1.50, 1.50};
    const double product[12] = {-0.15, 0.00, 0.00,  0.00, -0.10, 0.00,
                                0.00,  0.00, -0.04, 1.50, 1.50,  1.50};
    const int frozen[4] = {0, 0, 0, 1};
    const int numbers[4] = {1, 1, 1, 1};
    gpr_atoms_config_t description = gpr_atoms_config_defaults();
    description.n_atoms_total = 4;
    description.is_frozen = frozen;
    description.atomic_nrs = numbers;
    description.positions = handle_positions;
    gpr_atoms_t atoms = gpr_atoms_create(&description);
    LocalBandHalves out;
    EXPECT_NE(atoms, nullptr) << gpr_last_error();
    if (atoms == nullptr) return out;
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.verbose = 0;
    config.max_outer_iter = 1;
    config.conv_tol = 1.0;
    gpr_local_band_config_t local = gpr_local_band_config_defaults();
    local.initial_sweep = 0;
    local.inner_max = 1;
    local.refit_iters = 0;
    local.window = 4;
    local.phase = 0;
    EXPECT_EQ(gpr_request_prefactor(nullptr, nullptr, 0), GPR_SUCCESS);
    gpr_neb_t path =
        gpr_neb_search_local(harmonicBowl, nullptr, atoms, nullptr, reactant,
                             product, 12, 1, &config, &local);
    EXPECT_NE(path, nullptr) << gpr_last_error();
    if (path != nullptr) {
        for (int point = 0; point < 3; ++point) {
            gpr_htst_half_t half = freshHalf();
            EXPECT_EQ(gpr_neb_result_prefactor(path, point, &half, nullptr,
                                               nullptr, 0),
                      GPR_SUCCESS)
                << gpr_last_error();
            out.status[point] = half.status;
            out.n_modes[point] = half.n_modes;
            out.ln_sum[point] = half.ln_sum;
            out.ln_sum_std[point] = half.ln_sum_std;
        }
        gpr_neb_result_destroy(path);
    }
    gpr_atoms_destroy(atoms);
    gpr_htst_options_t off = gpr_htst_options_defaults();
    off.enabled = 0;
    EXPECT_EQ(gpr_request_prefactor(&off, nullptr, 0), GPR_SUCCESS);
    return out;
}

TEST(CapiHarmonicPrefactor, LocalBandHalvesIgnorePositionsStoredInTheHandle)
{
    // The band's R_initial places the frozen atom. A handle that carries
    // other reference positions, reused with box == NULL, must give the
    // halves of a handle without any.
    const double stale[12] = {5.0, 5.0, 5.0, 6.0, 6.0, 6.0,
                              7.0, 7.0, 7.0, 3.0, 3.0, 3.0};
    const LocalBandHalves fresh = localBandWithFrozenAtom(nullptr);
    const LocalBandHalves reused = localBandWithFrozenAtom(stale);
    for (int point = 0; point < 3; ++point) {
        EXPECT_EQ(reused.status[point], fresh.status[point]) << point;
        EXPECT_EQ(reused.n_modes[point], fresh.n_modes[point]) << point;
        EXPECT_EQ(reused.ln_sum[point], fresh.ln_sum[point]) << point;
        EXPECT_EQ(reused.ln_sum_std[point], fresh.ln_sum_std[point]) << point;
    }
}

/// A trained model of the harmonic bowl on n_atoms atoms around x0.
void trainBowl(Model& m, int n_atoms, const std::vector<double>& x0)
{
    const int d = 3 * n_atoms;
    const int n_train = 5;
    std::vector<double> R, E, G(static_cast<std::size_t>(n_train) * d);
    for (int i = 0; i < n_train; ++i) {
        std::vector<double> point = x0;
        if (i > 0)
            for (int k = 0; k < d; ++k)
                point[k] += 0.05 * std::sin(1.0 + 0.7 * i * (k + 1));
        double e = 0.0;
        harmonicBowl(d, point.data(), &e,
                     G.data() + static_cast<std::size_t>(i) * d, nullptr);
        R.insert(R.end(), point.begin(), point.end());
        E.push_back(e);
    }
    m.atoms = gpr_atoms_create_simple(n_atoms);
    ASSERT_NE(m.atoms, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 30;
    m.model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_EQ(gpr_model_init(m.model, &config, m.atoms), GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(
        gpr_model_train(m.model, R.data(), E.data(), G.data(), n_train, d),
        GPR_SUCCESS)
        << gpr_last_error();
}

TEST(CapiHarmonicPrefactor, SurrogateUncertaintyWorksPastFortyThreeMovingAtoms)
{
    // 44 atoms: 126 vibrational modes, one past the 123 that one joint
    // variance system could hold under the covariance memory guard.
    const int n_atoms = 44;
    const int d = 3 * n_atoms;
    std::vector<double> x0(d);
    for (int a = 0; a < n_atoms; ++a) {
        x0[3 * a] = 1.6 * (a % 4) + 0.1 * std::sin(a + 1.0);
        x0[3 * a + 1] = 1.6 * ((a / 4) % 4) + 0.1 * std::cos(2.0 * a);
        x0[3 * a + 2] = 1.6 * (a / 16) + 0.1 * std::sin(3.0 * a + 0.5);
    }
    Model m;
    ASSERT_NO_FATAL_FAILURE(trainBowl(m, n_atoms, x0));

    gpr_htst_options_t surrogate = withMode(GPR_HTST_SURROGATE);
    gpr_htst_half_t half = freshHalf();
    std::vector<double> frequencies(d);
    std::vector<int> flags(d);
    ASSERT_EQ(gpr_htst_half(m.model, nullptr, nullptr, &surrogate, nullptr, 0,
                            x0.data(), d, GPR_HTST_MINIMUM, frequencies.data(),
                            flags.data(), &half),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_NE(half.status, GPR_HTST_UNAVAILABLE) << gpr_last_error();
    EXPECT_EQ(half.source, GPR_HTST_SOURCE_SURROGATE);
    EXPECT_EQ(half.n_projected, 6);
    EXPECT_EQ(half.n_modes + half.n_negative, d - 6);
    EXPECT_TRUE(std::isfinite(half.ln_sum));
    EXPECT_TRUE(std::isfinite(half.ln_sum_std));
    EXPECT_GE(half.ln_sum_std, 0.0);

    // Refined with a small measured budget: the oracle is reached.
    gpr_htst_options_t refined = withMode(GPR_HTST_REFINED);
    refined.max_measured = 2;
    gpr_htst_half_t measured = freshHalf();
    ASSERT_EQ(gpr_htst_half(m.model, harmonicBowl, nullptr, &refined, nullptr,
                            0, x0.data(), d, GPR_HTST_MINIMUM,
                            frequencies.data(), flags.data(), &measured),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_NE(measured.status, GPR_HTST_UNAVAILABLE) << gpr_last_error();
    EXPECT_EQ(measured.source, GPR_HTST_SOURCE_REFINED);
    EXPECT_EQ(measured.oracle_calls, 4);
    EXPECT_EQ(measured.n_measured, 2);
}

TEST(CapiHarmonicPrefactor, UnavailableHalfKeepsSourceAndBookkeeping)
{
    // 1. No oracle and no vibrational mode: the half is the surrogate's.
    Model one;
    ASSERT_NO_FATAL_FAILURE(trainBowl(one, 1, {0.3, 0.1, -0.2}));
    gpr_htst_options_t surrogate = withMode(GPR_HTST_SURROGATE);
    const double at[3] = {0.3, 0.1, -0.2};
    gpr_htst_half_t empty = freshHalf();
    ASSERT_EQ(gpr_htst_half(one.model, nullptr, nullptr, &surrogate, nullptr, 0,
                            at, 3, GPR_HTST_MINIMUM, nullptr, nullptr, &empty),
              GPR_SUCCESS);
    EXPECT_EQ(empty.status, GPR_HTST_UNAVAILABLE);
    EXPECT_EQ(empty.source, GPR_HTST_SOURCE_SURROGATE);
    EXPECT_EQ(empty.oracle_calls, 0);
    EXPECT_EQ(empty.n_measured, 0);
}

/// A trained model of the Muller-Brown triatomic with the oracle's gradient.
struct TriatomicModel {
    gpr::InputParameters params = gpr::htst::searchParameters();
    gpr::AtomsConfiguration cfg;
    gpr::GaussianProcessRegression gp;
    Triatomic surface{mullerBrownInternal, kMbOffset};
    Counted oracle;
    Eigen::VectorXd x;

    TriatomicModel()
    {
        oracle.triatomic = &surface;
        const auto minimum = triatomic(kMbOffset, kMbMinimum);
        x = Eigen::Map<const Eigen::VectorXd>(minimum.data(), 9);
        const auto grid = triatomicGrid(kMbOffset, kMbMinimum, 0.06);
        gpr::Observation obs;
        obs.R.resize(static_cast<Eigen::Index>(grid.size()), 9);
        obs.E.resize(static_cast<Eigen::Index>(grid.size()), 1);
        obs.G.resize(static_cast<Eigen::Index>(grid.size()), 9);
        for (std::size_t r = 0; r < grid.size(); ++r) {
            double e = 0.0;
            std::vector<double> g(9);
            countedOracle(9, grid[r].data(), &e, g.data(), &oracle);
            obs.R.row(static_cast<Eigen::Index>(r)) =
                Eigen::Map<const Eigen::RowVectorXd>(grid[r].data(), 9);
            obs.E(static_cast<Eigen::Index>(r), 0) = e;
            obs.G.row(static_cast<Eigen::Index>(r)) =
                Eigen::Map<const Eigen::RowVectorXd>(g.data(), 9);
        }
        cfg.n_pt = 1;
        cfg.pairtype.resize(1, 1);
        cfg.pairtype.setZero();
        cfg.atoms_mov.type.resize(1, 3);
        cfg.atoms_mov.type.setZero();
        cfg.is_frozen.resize(1, 3);
        cfg.is_frozen.setConstant(MOVING_ATOM);
        cfg.atomicNrs.resize(1, 3);
        cfg.atomicNrs.setOnes();
        cfg.id.resize(1, 3);
        cfg.id << 0, 1, 2;
        gp.initialize(params, cfg);
        gp.setUseZBLPriorMean(false);
        gp.setUseFFPriorMean(false);
        gp.setHyperparameters(obs, cfg);
        gp.optimize(obs);
    }

    Eigen::VectorXd gradient(const Eigen::VectorXd& at)
    {
        double e = 0.0;
        Eigen::VectorXd g(9);
        countedOracle(9, at.data(), &e, g.data(), &oracle);
        return g;
    }
};

TEST(CapiHarmonicPrefactor, FailedVarianceQueryKeepsTheCompletedRounds)
{
    // The oracle invalidates the factorisation on its fourth call, the end
    // of the second measured direction. The next round's variance query is
    // refused, and the half keeps the calls, the measured count and the
    // flags of the rounds that finished.
    TriatomicModel m;
    int calls = 0;
    const gpr::htst::GradientOracle oracle =
        [&](const Eigen::VectorXd& at) -> Eigen::VectorXd {
        if (++calls == 4) (void)m.gp.setLikelihoodNoiseVariance(0.5, nullptr);
        return m.gradient(at);
    };
    gpr::htst::Options options;
    options.tolerance = 1e-14;
    const gpr::htst::Half half = gpr::htst::refined(
        m.gp, oracle, m.x, gpr::htst::Kind::Minimum, options);
    EXPECT_EQ(half.status, gpr::htst::Status::Unavailable);
    EXPECT_FALSE(half.message.empty());
    EXPECT_EQ(half.source, gpr::htst::Source::Refined);
    EXPECT_EQ(half.oracle_calls, 4);
    EXPECT_EQ(half.n_measured, 2);
    EXPECT_EQ(half.measured.size(), 3u);
}

TEST(CapiHarmonicPrefactor, NonFiniteMeasuredActionIsUnavailableNotACrash)
{
    // The central difference of two finite gradients overflows to inf. The
    // spectrum of the missing completed Hessian used to be taken anyway.
    TriatomicModel m;
    int calls = 0;
    const Eigen::VectorXd centre = m.x;
    const gpr::htst::GradientOracle oracle =
        [&](const Eigen::VectorXd& at) -> Eigen::VectorXd {
        ++calls;
        Eigen::VectorXd g(9);
        for (int i = 0; i < 9; ++i)
            g(i) = at(i) >= centre(i) ? 1.7e308 : -1.7e308;
        return g;
    };
    gpr::htst::Half half;
    ASSERT_NO_THROW(half = gpr::htst::refined(m.gp, oracle, m.x,
                                              gpr::htst::Kind::Minimum,
                                              gpr::htst::Options{}));
    EXPECT_EQ(half.status, gpr::htst::Status::Unavailable);
    EXPECT_FALSE(half.message.empty());
    EXPECT_EQ(half.source, gpr::htst::Source::Refined);
    EXPECT_EQ(half.oracle_calls, 2);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(half.n_measured, 1);
    EXPECT_EQ(half.measured.size(), 3u);
}

TEST(CapiHarmonicPrefactor, RefinedOracleRunsWithoutTheModelLock)
{
    const std::vector<double> x0 = {0.0, 0.0, 0.0, 1.6, 0.1, 0.0,
                                    0.1, 1.6, 0.2, 1.5, 1.7, 1.4};
    Model m;
    ASSERT_NO_FATAL_FAILURE(trainBowl(m, 4, x0));
    struct Probe {
        gpr_model_t model;
        const double* x;
        std::future<int> other;
        bool reached = false;
        bool answered = false;
    } probe{m.model, x0.data(), {}};
    const auto oracle = [](int n, const double* x, double* e, double* g,
                           void* data) {
        auto* p = static_cast<Probe*>(data);
        if (!p->reached) {
            p->reached = true;
            // Another thread asks the same model for a surrogate half. It
            // can only finish if this callback does not hold the lock.
            p->other = std::async(std::launch::async, [p] {
                gpr_htst_options_t surrogate = gpr_htst_options_defaults();
                surrogate.mode = GPR_HTST_SURROGATE;
                gpr_htst_half_t half;
                std::memset(&half, 0, sizeof half);
                half.struct_size = sizeof half;
                return gpr_htst_half(p->model, nullptr, nullptr, &surrogate,
                                     nullptr, 0, p->x, 12, GPR_HTST_MINIMUM,
                                     nullptr, nullptr, &half);
            });
            p->answered = p->other.wait_for(std::chrono::seconds(5)) ==
                          std::future_status::ready;
        }
        harmonicBowl(n, x, e, g, nullptr);
    };
    gpr_htst_options_t refined = withMode(GPR_HTST_REFINED);
    gpr_htst_half_t half = freshHalf();
    ASSERT_EQ(
        gpr_htst_half(m.model, oracle, &probe, &refined, nullptr, 0, x0.data(),
                      12, GPR_HTST_MINIMUM, nullptr, nullptr, &half),
        GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_TRUE(probe.reached);
    EXPECT_TRUE(probe.answered)
        << "a derivative call from another thread waited on the oracle";
    ASSERT_TRUE(probe.other.valid());
    EXPECT_EQ(probe.other.get(), GPR_SUCCESS);
}

TEST(CapiHarmonicPrefactor, MeasuredWithModelMatchesRefinedGeometryRules)
{
    // 1. C API MEASURED with an anchored (frozen-atom) model applies the same
    //    geometry projection rules as REFINED (n_projected == 0, n_modes == 3),
    //    while model == nullptr keeps the caller's projection flags.
    const std::vector<double> x0 = {0.2, -0.1, 0.4};
    const int frozen_flags[2] = {0, 1};
    const double ref_positions[6] = {0.2, -0.1, 0.4, 2.0, 0.0, 0.0};
    gpr_atoms_config_t acfg = gpr_atoms_config_defaults();
    acfg.n_atoms_total = 2;
    acfg.is_frozen = frozen_flags;
    acfg.positions = ref_positions;

    Model anchored;
    anchored.atoms = gpr_atoms_create(&acfg);
    ASSERT_NE(anchored.atoms, nullptr) << gpr_last_error();
    gpr_model_config_t mcfg = gpr_model_config_defaults();
    mcfg.max_iter = 30;
    anchored.model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_EQ(gpr_model_init(anchored.model, &mcfg, anchored.atoms),
              GPR_SUCCESS)
        << gpr_last_error();
    const int n_train = 5;
    std::vector<double> R, E, G(static_cast<std::size_t>(n_train) * 3);
    for (int i = 0; i < n_train; ++i) {
        std::vector<double> pt = x0;
        if (i > 0)
            for (int k = 0; k < 3; ++k)
                pt[k] += 0.05 * std::sin(1.0 + 0.7 * i * (k + 1));
        double e = 0.0;
        harmonicBowl(3, pt.data(), &e,
                     G.data() + static_cast<std::size_t>(i) * 3, nullptr);
        R.insert(R.end(), pt.begin(), pt.end());
        E.push_back(e);
    }
    ASSERT_EQ(gpr_model_train(anchored.model, R.data(), E.data(), G.data(),
                              n_train, 3),
              GPR_SUCCESS)
        << gpr_last_error();

    gpr_htst_options_t refined_opts = gpr_htst_options_defaults();
    gpr_htst_options_t measured_opts = withMode(GPR_HTST_MEASURED);
    ASSERT_EQ(measured_opts.project_translation, 1);
    ASSERT_EQ(measured_opts.project_rotation, 1);

    gpr_htst_half_t half_refined = freshHalf();
    ASSERT_EQ(gpr_htst_half(anchored.model, harmonicBowl, nullptr,
                            &refined_opts, nullptr, 0, x0.data(), 3,
                            GPR_HTST_MINIMUM, nullptr, nullptr, &half_refined),
              GPR_SUCCESS)
        << gpr_last_error();
    gpr_htst_half_t half_measured = freshHalf();
    ASSERT_EQ(gpr_htst_half(anchored.model, harmonicBowl, nullptr,
                            &measured_opts, nullptr, 0, x0.data(), 3,
                            GPR_HTST_MINIMUM, nullptr, nullptr, &half_measured),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(half_refined.status, GPR_HTST_OK);
    EXPECT_EQ(half_measured.status, GPR_HTST_OK);
    EXPECT_EQ(half_refined.n_projected, 0);
    EXPECT_EQ(half_measured.n_projected, 0);
    EXPECT_EQ(half_refined.n_modes, 3);
    EXPECT_EQ(half_measured.n_modes, 3);
    EXPECT_NEAR(half_measured.ln_sum, half_refined.ln_sum, 1e-6);

    gpr_htst_half_t no_model = freshHalf();
    ASSERT_EQ(gpr_htst_half(nullptr, harmonicBowl, nullptr, &measured_opts,
                            nullptr, 0, x0.data(), 3, GPR_HTST_MINIMUM, nullptr,
                            nullptr, &no_model),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(no_model.n_projected, 3);
    EXPECT_EQ(no_model.n_modes, 0);

    // 2. Non-null dead handle in MEASURED mode is rejected cleanly.
    gpr_model_t dead = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(dead, nullptr);
    gpr_model_destroy(dead);
    gpr_htst_half_t dead_half = freshHalf();
    EXPECT_EQ(gpr_htst_half(dead, harmonicBowl, nullptr, &measured_opts,
                            nullptr, 0, x0.data(), 3, GPR_HTST_MINIMUM, nullptr,
                            nullptr, &dead_half),
              GPR_ERR_NULL_HANDLE);

    // 3. Periodic MIC cell drops rotation projection while keeping translations
    //    for both refined() and measured() via geometryOptions().
    gpr::AtomsConfiguration periodic_cfg;
    periodic_cfg.n_pt = 1;
    periodic_cfg.pairtype.resize(1, 1);
    periodic_cfg.pairtype.setZero();
    periodic_cfg.atoms_mov.type.resize(1, 3);
    periodic_cfg.atoms_mov.type.setZero();
    periodic_cfg.is_frozen.resize(1, 3);
    periodic_cfg.is_frozen.setConstant(MOVING_ATOM);
    periodic_cfg.atomicNrs.resize(1, 3);
    periodic_cfg.atomicNrs.setOnes();
    periodic_cfg.id.resize(1, 3);
    periodic_cfg.id << 0, 1, 2;
    periodic_cfg.cell[0] = periodic_cfg.cell[4] = periodic_cfg.cell[8] = 20.0;

    Eigen::VectorXd x_per(9);
    x_per << 0.0, 0.0, 0.0, 1.5, 0.1, 0.0, 0.1, 1.4, 0.2;
    const auto bowl_grad = [](const Eigen::VectorXd& p) -> Eigen::VectorXd {
        return p;
    };
    gpr::Observation obs;
    obs.R.resize(5, 9);
    obs.E.resize(5, 1);
    obs.G.resize(5, 9);
    for (int i = 0; i < 5; ++i) {
        Eigen::VectorXd pt = x_per;
        if (i > 0)
            for (int k = 0; k < 9; ++k)
                pt(k) += 0.05 * std::sin(1.0 + 0.7 * i * (k + 1));
        obs.R.row(i) = pt.transpose();
        obs.E(i, 0) = 0.5 * pt.squaredNorm();
        obs.G.row(i) = pt.transpose();
    }
    gpr::InputParameters params = gpr::htst::searchParameters();
    params.max_iter.value = 30;
    gpr::GaussianProcessRegression gp_per;
    gp_per.initialize(params, periodic_cfg);
    gp_per.setUseZBLPriorMean(false);
    gp_per.setUseFFPriorMean(false);
    gp_per.setHyperparameters(obs, periodic_cfg);
    gp_per.optimize(obs);

    const gpr::htst::Options defaults{};
    const gpr::htst::Half per_refined = gpr::htst::refined(
        gp_per, bowl_grad, x_per, gpr::htst::Kind::Minimum, defaults);
    const gpr::htst::Half per_measured = gpr::htst::measured(
        bowl_grad, x_per, gpr::htst::Kind::Minimum,
        gpr::htst::geometryOptions(defaults, gp_per.getAtomsConfig(),
                                   x_per.size()));
    EXPECT_EQ(per_refined.status, gpr::htst::Status::Ok);
    EXPECT_EQ(per_measured.status, gpr::htst::Status::Ok);
    EXPECT_EQ(per_refined.n_projected, 3);
    EXPECT_EQ(per_measured.n_projected, 3);
    EXPECT_EQ(per_refined.n_modes, 6);
    EXPECT_EQ(per_measured.n_modes, 6);
    EXPECT_NEAR(per_measured.ln_sum, per_refined.ln_sum, 1e-6);
}

TEST(CapiHarmonicPrefactor, MeasuredMassesRejectModelCoordinateMismatch)
{
    // Caller masses plus a trained model whose length is not x must fail
    // on the same path as a refined n_coords mismatch, with no half.
    const std::vector<double> trained_x = {0.2, -0.1, 0.4};
    Model trained;
    ASSERT_NO_FATAL_FAILURE(trainBowl(trained, 1, trained_x));
    gpr_htst_options_t measured = withMode(GPR_HTST_MEASURED);
    const double masses_two[2] = {2.0, 3.0};
    const double x6[6] = {0.2, -0.1, 0.4, 1.0, 0.2, -0.3};
    gpr_htst_half_t rejected = freshHalf();
    EXPECT_EQ(gpr_htst_half(trained.model, harmonicBowl, nullptr, &measured,
                            masses_two, 2, x6, 6, GPR_HTST_MINIMUM, nullptr,
                            nullptr, &rejected),
              GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("n_coords mismatch"),
              std::string::npos);

    const double mass_one[1] = {2.0};
    gpr_htst_half_t accepted = freshHalf();
    EXPECT_EQ(gpr_htst_half(trained.model, harmonicBowl, nullptr, &measured,
                            mass_one, 1, trained_x.data(), 3, GPR_HTST_MINIMUM,
                            nullptr, nullptr, &accepted),
              GPR_SUCCESS)
        << gpr_last_error();
}

}  // namespace
