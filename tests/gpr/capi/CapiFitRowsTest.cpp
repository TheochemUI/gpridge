// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// gpr_model_set_fit_rows limits the observations behind the fitted
// hyperparameters. These tests check the setting, that a prediction
// conditions on every observation whatever the limit is, and that the order
// of the observations changes a fit with a limit and leaves a fit without one
// alone.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "DenseJointReference.h"
#include "gpr/capi/gpridge_c.h"

namespace {

namespace reference = dense_joint_reference;
using Real = reference::Real;
using Order = std::vector<int>;

constexpr int kAtoms = 3;
constexpr int kCoords = 3 * kAtoms;
constexpr int kRows = 11;
constexpr int kDefaultFitRows = 5;
constexpr int kUntouched = -7;
constexpr std::array<int, 2> kBackends = {GPR_HSSVD_BACKEND_HSSVD,
                                          GPR_HSSVD_BACKEND_CHOLESKY};

struct Data {
    std::vector<double> R, E, G;
    [[nodiscard]] int rows() const
    {
        return static_cast<int>(E.size());
    }
};

/// A Lennard-Jones trimer near its minimum, displaced by sines of
/// incommensurate frequency.
std::vector<double> trimer(int index)
{
    std::vector<double> x = {0.0, 0.0, 0.0, 1.3, 0.0, 0.1, 0.6, 1.1, -0.1};
    for (int c = 0; c < kCoords; ++c)
        x[static_cast<std::size_t>(c)] +=
            0.11 * std::sin(1.7 * (index + 1) * (c + 2) + 0.3 * c);
    return x;
}

Data sample(int first, int count)
{
    Data data;
    for (int r = first; r < first + count; ++r) {
        const std::vector<double> x = trimer(r);
        double energy = 0.0;
        std::vector<double> gradient(kCoords);
        EXPECT_EQ(gpr_potential_lj(x.data(), kAtoms, 1.0, 1.0, &energy,
                                   gradient.data()),
                  GPR_SUCCESS);
        data.R.insert(data.R.end(), x.begin(), x.end());
        data.E.push_back(energy);
        data.G.insert(data.G.end(), gradient.begin(), gradient.end());
    }
    return data;
}

Data inOrder(const Data& data, const Order& order)
{
    Data out;
    for (const int r: order) {
        out.R.insert(out.R.end(), data.R.begin() + r * kCoords,
                     data.R.begin() + (r + 1) * kCoords);
        out.E.push_back(data.E[static_cast<std::size_t>(r)]);
        out.G.insert(out.G.end(), data.G.begin() + r * kCoords,
                     data.G.begin() + (r + 1) * kCoords);
    }
    return out;
}

/// The rows in the given order, reversed, and in two strides. Row i of a
/// stride is row (step * i + shift) mod rows, a permutation because kRows is
/// prime.
std::vector<Order> orders()
{
    Order same(kRows), reversed(kRows), third(kRows), seventh(kRows);
    std::iota(same.begin(), same.end(), 0);
    std::reverse_copy(same.begin(), same.end(), reversed.begin());
    for (int i = 0; i < kRows; ++i) {
        third[static_cast<std::size_t>(i)] = (3 * i + 1) % kRows;
        seventh[static_cast<std::size_t>(i)] = (7 * i + 5) % kRows;
    }
    return {same, reversed, third, seventh};
}

struct Model {
    gpr_atoms_t atoms = gpr_atoms_create_simple(kAtoms);
    gpr_model_t handle = nullptr;
    explicit Model(gpr_model_type_t type = GPR_MODEL_GP)
        : handle(gpr_model_create(type))
    {
    }
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model()
    {
        gpr_model_destroy(handle);
        gpr_atoms_destroy(atoms);
    }
    [[nodiscard]] int fitRows() const
    {
        int rows = kUntouched;
        EXPECT_EQ(gpr_model_get_fit_rows(handle, &rows), GPR_SUCCESS);
        return rows;
    }
};

/// The noise keeps the covariance well conditioned, so that the bounds below
/// are small, and both tolerances lie below the rounding term of
/// hyperparameterBound(), so that rounding is what it measures.
gpr_model_config_t settings(int backend)
{
    gpr_model_config_t config = gpr_model_config_defaults();
    config.sigma2 = 0.1;
    config.jitter_sigma2 = 1e-3;
    config.tol_func = 1e-9;
    config.tol_sol = 1e-9;
    config.use_hssvd_backend = backend;
    return config;
}

void initialise(Model& model, const gpr_model_config_t& config, int fit_rows)
{
    ASSERT_EQ(gpr_model_init(model.handle, &config, model.atoms), GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(gpr_model_set_fit_rows(model.handle, fit_rows), GPR_SUCCESS)
        << gpr_last_error();
}

void train(Model& model, const Data& data)
{
    ASSERT_EQ(gpr_model_train(model.handle, data.R.data(), data.E.data(),
                              data.G.data(), data.rows(), kCoords),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_STREQ(gpr_model_fit_stop_reason(model.handle), "library");
}

void append(Model& model, const Data& data)
{
    ASSERT_EQ(gpr_model_update(model.handle, data.R.data(), data.E.data(),
                               data.G.data(), data.rows(), kCoords),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_STREQ(gpr_model_fit_stop_reason(model.handle), "library");
}

reference::LogParameters fitted(const Model& model)
{
    EXPECT_EQ(gpr_model_n_lengthscales(model.handle), 1);
    double length_scale = 0.0, signal_variance = 0.0;
    EXPECT_EQ(gpr_model_get_lengthscales(model.handle, &length_scale),
              GPR_SUCCESS);
    EXPECT_EQ(gpr_model_get_magn_sigma2(model.handle, &signal_variance),
              GPR_SUCCESS);
    return {std::log(static_cast<Real>(signal_variance)),
            std::log(static_cast<Real>(length_scale))};
}

Real distance(const reference::LogParameters& a,
              const reference::LogParameters& b)
{
    return std::hypot(a.signal_variance - b.signal_variance,
                      a.length_scale - b.length_scale);
}

/// Energies and gradients at Q in the channel order of the reference.
reference::Vector predictions(const Model& model, const std::vector<double>& Q)
{
    const int n = static_cast<int>(Q.size()) / kCoords;
    std::vector<double> energy(static_cast<std::size_t>(n)), gradient(Q.size());
    EXPECT_EQ(
        gpr_model_predict_batch(model.handle, Q.data(), energy.data(),
                                gradient.data(), nullptr, nullptr, n, kCoords),
        GPR_SUCCESS)
        << gpr_last_error();
    reference::Vector out(n * (1 + kCoords));
    for (int b = 0; b < n; ++b) {
        out(b) = energy[static_cast<std::size_t>(b)];
        for (int c = 0; c < kCoords; ++c)
            out((1 + c) * n + b) =
                gradient[static_cast<std::size_t>(b * kCoords + c)];
    }
    return out;
}

Real largest(const reference::Vector& values)
{
    return values.cwiseAbs().maxCoeff();
}

reference::Posterior posterior(const Data& data,
                               const reference::LogParameters& w, Real noise)
{
    const Real jitter = settings(GPR_HSSVD_BACKEND_CHOLESKY).jitter_sigma2;
    return {data.R, data.E, data.G, kCoords, w, noise, jitter};
}

reference::Posterior posterior(const Data& data,
                               const reference::LogParameters& w)
{
    return posterior(data, w, settings(GPR_HSSVD_BACKEND_CHOLESKY).sigma2);
}

// The rounding bounds below use one constant, gamma = 8 M u for M scalar
// observations and the unit roundoff u. A solve with a computed Cholesky
// factor is exact for a matrix K + D with
//
//   |D|_2 <= (3 M + 1) u | |R^T| |R| |_2 <= (3 M + 1) u |R|_F^2
//          = (3 M + 1) u tr(K)
//
// (N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
// SIAM 2002, doi:10.1137/1.9780898718027, Theorem 10.4). gamma counts it for
// the library and again for the reference, whose long double is a double on
// some platforms, and leaves 2 M u for the entries of K, the mean and the
// scale of the energies, which carry a few u each.
Real roundingUnit(const reference::Posterior& dense)
{
    return static_cast<Real>(4 * dense.weights().size()) *
           std::numeric_limits<double>::epsilon();
}

/// Largest distance between two fits that differ in the order of the rows.
///
/// Both fits minimise J(w) = NLML(w) + prior(w) over w = (log s2, log l), and
/// J does not depend on the order. The prior terms are convex in w, so along
/// the segment between the two results the Hessian of J is at least mu, the
/// smallest eigenvalue of the Hessian of the NLML. J is therefore not flat,
/// and each fit ends on the gradient test: its computed gradient is no longer
/// than tau = min(tol_func, tol_sol) and is off by at most delta, so
///
///   |w_A - w_B| <= |grad J(w_A) - grad J(w_B)| / mu <= 2 (tau + delta) / mu.
///
/// Half of the eigenvalue at one end leaves room for its change along the
/// segment, which is of the order of the segment. A perturbation D of K moves
/// the component tr(K^-1 K_i) / 2 - a^T K_i a / 2 of the gradient, a = K^-1 y,
/// by at most
///
///   delta_i = |D|_2 (|K^-1|_F |K^-1 K_i|_F / 2 + |a| |K^-1 K_i a|),
///
/// where the trace takes a separate D for each column it solves.
Real hyperparameterBound(const reference::Posterior& dense)
{
    const gpr_model_config_t config = settings(GPR_HSSVD_BACKEND_CHOLESKY);
    const Eigen::Index m = dense.weights().size();
    const reference::Vector& a = dense.weights();
    const reference::Matrix inverse =
        dense.solve(reference::Matrix::Identity(m, m));
    const Real perturbation = roundingUnit(dense) * dense.covariance().trace();
    Real squares = 0;
    for (const reference::Matrix& slope: dense.covarianceSlopes()) {
        const reference::Matrix solved = dense.solve(slope);
        const Real delta = perturbation * (inverse.norm() * solved.norm() / 2 +
                                           a.norm() * (solved * a).norm());
        squares += delta * delta;
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<Real, 2, 2>> spectrum(
        dense.objectiveHessian());
    const Real curvature = spectrum.eigenvalues()(0) / 2;
    EXPECT_GT(curvature, 0);
    const Real tolerance = std::min(config.tol_func, config.tol_sol);
    return 2 * (tolerance + std::sqrt(squares)) / curvature;
}

/// Rounding of the posterior mean f = mean + scale k^T a in every channel:
///   gamma (scale (tr(K) |K^-1 k| |a| + |k|^T |a|) + |f|).
reference::Vector predictionRounding(const reference::Posterior& dense,
                                     const std::vector<double>& Q)
{
    const reference::Matrix k = dense.cross(Q);
    const reference::Vector& a = dense.weights();
    const reference::Matrix solved = dense.solve(k.transpose());
    const reference::Vector solve_error = dense.covariance().trace() *
                                          a.norm() *
                                          solved.colwise().norm().transpose();
    return roundingUnit(dense) *
           (dense.scale() * (solve_error + k.cwiseAbs() * a.cwiseAbs()) +
            dense.mean(Q).cwiseAbs());
}

class CapiFitRowsModel : public ::testing::TestWithParam<gpr_model_type_t> { };

TEST_P(CapiFitRowsModel, ReturnsWhatWasSet)
{
    Model model(GetParam());
    const gpr_model_config_t config = gpr_model_config_defaults();
    ASSERT_EQ(gpr_model_init(model.handle, &config, model.atoms), GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(model.fitRows(), kDefaultFitRows);
    for (const int rows: {0, 1, 2, 7, 1000}) {
        EXPECT_EQ(gpr_model_set_fit_rows(model.handle, rows), GPR_SUCCESS);
        EXPECT_EQ(model.fitRows(), rows);
    }
    // The largest int is how the library stores "every observation".
    EXPECT_EQ(
        gpr_model_set_fit_rows(model.handle, std::numeric_limits<int>::max()),
        GPR_SUCCESS);
    EXPECT_EQ(model.fitRows(), 0);
    // A new initialisation rebuilds the model with the library default.
    ASSERT_EQ(gpr_model_init(model.handle, &config, model.atoms), GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(model.fitRows(), kDefaultFitRows);
}

TEST_P(CapiFitRowsModel, RefusesBadArguments)
{
    Model model(GetParam());
    int rows = kUntouched;
    EXPECT_EQ(gpr_model_set_fit_rows(model.handle, 3), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_get_fit_rows(model.handle, &rows), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(rows, kUntouched);

    ASSERT_NO_FATAL_FAILURE(initialise(model, gpr_model_config_defaults(), 4));
    for (const int bad: {-1, std::numeric_limits<int>::min()}) {
        EXPECT_EQ(gpr_model_set_fit_rows(model.handle, bad),
                  GPR_ERR_INVALID_ARG);
        EXPECT_NE(std::string(gpr_last_error()).find("rows"),
                  std::string::npos);
        EXPECT_EQ(model.fitRows(), 4);
    }
    EXPECT_EQ(gpr_model_get_fit_rows(model.handle, nullptr),
              GPR_ERR_INVALID_ARG);

    EXPECT_NE(gpr_model_set_fit_rows(nullptr, 3), GPR_SUCCESS);
    EXPECT_NE(gpr_model_get_fit_rows(nullptr, &rows), GPR_SUCCESS);
    EXPECT_EQ(rows, kUntouched);
}

TEST_P(CapiFitRowsModel, ALimitThatHoldsEveryRowIsNoLimit)
{
    const Data data = sample(0, kRows);
    const std::vector<double> Q = sample(40, 3).R;
    Model full(GetParam());
    ASSERT_NO_FATAL_FAILURE(
        initialise(full, settings(GPR_HSSVD_BACKEND_DEFAULT), 0));
    ASSERT_NO_FATAL_FAILURE(train(full, data));
    for (const int rows: {kRows, kRows + 3}) {
        SCOPED_TRACE(rows);
        Model model(GetParam());
        ASSERT_NO_FATAL_FAILURE(
            initialise(model, settings(GPR_HSSVD_BACKEND_DEFAULT), rows));
        ASSERT_NO_FATAL_FAILURE(train(model, data));
        EXPECT_EQ(distance(fitted(model), fitted(full)), 0);
        EXPECT_EQ(predictions(model, Q), predictions(full, Q));
        EXPECT_EQ(model.fitRows(), rows);
    }
}

INSTANTIATE_TEST_SUITE_P(Models, CapiFitRowsModel,
                         ::testing::Values(GPR_MODEL_GP, GPR_MODEL_TP),
                         [](const auto& info) {
                             return info.param == GPR_MODEL_GP
                                        ? std::string("Gaussian")
                                        : std::string("StudentT");
                         });

TEST(CapiFitRows, TheOrderOfTheRowsOnlyMovesAFitWithALimit)
{
    const Data data = sample(0, kRows);
    const std::vector<double> Q = sample(40, 3).R;
    for (const int backend: kBackends) {
        SCOPED_TRACE("backend " + std::to_string(backend));
        const gpr_model_config_t config = settings(backend);
        // The HS-SVD posterior drops the eigenvalues of the kernel below a
        // fraction of the noise, an error the rounding bound does not count.
        const bool exact_posterior = backend == GPR_HSSVD_BACKEND_CHOLESKY;

        Model first;
        ASSERT_NO_FATAL_FAILURE(initialise(first, config, 0));
        ASSERT_NO_FATAL_FAILURE(train(first, data));
        const reference::LogParameters w = fitted(first);
        const reference::Vector mean = predictions(first, Q);
        const reference::Posterior dense = posterior(data, w);
        const Real bound = hyperparameterBound(dense);
        const reference::Vector mean_bound =
            bound * dense.meanSlopes(Q).rowwise().norm() +
            2 * predictionRounding(dense, Q);

        Real moved_by_limit = 0;
        Real mean_moved_by_limit = 0;
        reference::LogParameters limited_w;
        reference::Vector limited_mean;
        for (const Order& order: orders()) {
            SCOPED_TRACE("first row " + std::to_string(order.front()) +
                         ", last row " + std::to_string(order.back()));
            const Data permuted = inOrder(data, order);
            Model model;
            ASSERT_NO_FATAL_FAILURE(initialise(model, config, 0));
            ASSERT_NO_FATAL_FAILURE(train(model, permuted));
            EXPECT_LE(distance(fitted(model), w), bound);
            if (exact_posterior) {
                const reference::Vector change = predictions(model, Q) - mean;
                for (Eigen::Index i = 0; i < change.size(); ++i)
                    EXPECT_LE(std::abs(change(i)), mean_bound(i))
                        << "channel " << i;
            }

            Model limited;
            ASSERT_NO_FATAL_FAILURE(
                initialise(limited, config, kDefaultFitRows));
            ASSERT_NO_FATAL_FAILURE(train(limited, permuted));
            EXPECT_EQ(limited.fitRows(), kDefaultFitRows);
            if (limited_mean.size() == 0) {
                limited_w = fitted(limited);
                limited_mean = predictions(limited, Q);
            }
            moved_by_limit =
                std::max(moved_by_limit, distance(fitted(limited), limited_w));
            mean_moved_by_limit =
                std::max(mean_moved_by_limit,
                         largest(predictions(limited, Q) - limited_mean));
        }
        // Without a visible effect of the order here, the bounds above would
        // hold for any implementation.
        EXPECT_GT(moved_by_limit, 1000 * bound);
        EXPECT_GT(mean_moved_by_limit, 1000 * mean_bound.maxCoeff());
    }
}

TEST(CapiFitRows, AnUpdateKeepsTheLimit)
{
    constexpr int kFirst = 6;
    const Data start = sample(0, kFirst);
    const Data appended = sample(kFirst, kRows - kFirst);
    Order reversed(static_cast<std::size_t>(kRows - kFirst));
    std::iota(reversed.rbegin(), reversed.rend(), 0);
    const std::array<Data, 2> blocks = {appended, inOrder(appended, reversed)};

    // The hyperparameters after each of the two updates.
    const auto fits = [&](int fit_rows) {
        std::array<reference::LogParameters, 2> w;
        for (std::size_t k = 0; k < blocks.size(); ++k) {
            Model model;
            initialise(model, settings(GPR_HSSVD_BACKEND_CHOLESKY), fit_rows);
            train(model, start);
            append(model, blocks[k]);
            EXPECT_EQ(gpr_model_n_observations(model.handle), kRows);
            EXPECT_EQ(model.fitRows(), fit_rows);
            w[k] = fitted(model);
        }
        return w;
    };
    const auto every_row = fits(0);
    const auto two_rows = fits(2);
    ASSERT_FALSE(HasFatalFailure());
    const Real bound =
        hyperparameterBound(posterior(sample(0, kRows), every_row[0]));
    EXPECT_LE(distance(every_row[0], every_row[1]), bound);
    EXPECT_GT(distance(two_rows[0], two_rows[1]), 1000 * bound);
}

TEST(CapiFitRows, EveryRowStandsBehindAPrediction)
{
    const Data data = sample(0, kRows);
    const std::vector<double> Q = sample(40, 3).R;
    for (const int rows: {2, kDefaultFitRows}) {
        SCOPED_TRACE(rows);
        Model model;
        ASSERT_NO_FATAL_FAILURE(
            initialise(model, settings(GPR_HSSVD_BACKEND_CHOLESKY), rows));
        ASSERT_NO_FATAL_FAILURE(train(model, data));
        const reference::LogParameters w = fitted(model);
        const reference::Vector mean = predictions(model, Q);
        const reference::Posterior dense = posterior(data, w);
        const reference::Vector expected = dense.mean(Q);
        const reference::Vector bound = predictionRounding(dense, Q);
        for (Eigen::Index i = 0; i < mean.size(); ++i)
            EXPECT_LE(std::abs(mean(i) - expected(i)), bound(i))
                << "channel " << i;
        // Any one row less is visible at Q.
        for (int left_out = 0; left_out < kRows; ++left_out) {
            Order kept;
            for (int r = 0; r < kRows; ++r)
                if (r != left_out) kept.push_back(r);
            EXPECT_GT(largest(posterior(inOrder(data, kept), w).mean(Q) - mean),
                      1000 * bound.maxCoeff())
                << "row " << left_out;
        }
    }
}

TEST(CapiFitRows, ATrainedPosteriorKeepsItsHyperparameters)
{
    const Data data = sample(0, kRows);
    const std::vector<double> Q = sample(40, 3).R;
    Model model;
    ASSERT_NO_FATAL_FAILURE(
        initialise(model, settings(GPR_HSSVD_BACKEND_CHOLESKY), 3));
    ASSERT_NO_FATAL_FAILURE(train(model, data));
    EXPECT_EQ(model.fitRows(), 3);
    const reference::LogParameters w = fitted(model);
    const reference::Vector mean = predictions(model, Q);

    ASSERT_EQ(gpr_model_set_fit_rows(model.handle, 0), GPR_SUCCESS);
    EXPECT_EQ(distance(fitted(model), w), 0);
    EXPECT_EQ(predictions(model, Q), mean);

    ASSERT_NO_FATAL_FAILURE(train(model, data));
    EXPECT_GT(distance(fitted(model), w), 0.01);
    EXPECT_EQ(model.fitRows(), 0);
}

// The bounds rest on the derivatives of the reference, so those are checked
// too: against the prior-free fit of the library, which ends where the
// gradient of the NLML alone vanishes, and against central differences.
TEST(CapiFitRows, TheReferenceObjectiveIsTheOneTheLibraryFits)
{
    // This fit learns the noise variance as well. Errors in the observations
    // keep the fitted value away from zero.
    Data data = sample(0, kRows);
    for (std::size_t i = 0; i < data.E.size(); ++i)
        data.E[i] += 0.1 * std::sin(3.1 * static_cast<double>(i + 1));
    for (std::size_t i = 0; i < data.G.size(); ++i)
        data.G[i] += 0.1 * std::sin(2.3 * static_cast<double>(i + 1));
    Model model;
    ASSERT_NO_FATAL_FAILURE(
        initialise(model, settings(GPR_HSSVD_BACKEND_CHOLESKY), 0));
    gpr_marginal_likelihood_report_t report;
    double length_scale = 0.0;
    ASSERT_EQ(gpr_model_train_marginal_likelihood_checked(
                  model.handle, data.R.data(), data.R.size(), data.E.data(),
                  data.E.size(), data.G.data(), data.G.size(), data.rows(),
                  kCoords, &report, &length_scale, 1),
              GPR_SUCCESS)
        << gpr_last_error();
    const reference::LogParameters w = fitted(model);
    const Real noise = report.noise_variance;
    const reference::Posterior dense = posterior(data, w, noise);
    const Eigen::Matrix<Real, 2, 1> gradient = dense.objectiveGradient();
    const Eigen::Matrix<Real, 2, 2> hessian = dense.objectiveHessian();
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<Real, 2, 2>> spectrum(
        hessian);
    // hyperparameterBound() is 4 (tau + delta) over the smallest eigenvalue.
    EXPECT_LE(gradient.norm(),
              hyperparameterBound(dense) * spectrum.eigenvalues()(0) / 4);

    // The report is in physical units, a change of variables by the scale. A
    // perturbation D of K moves (y^T K^-1 y + log det K) / 2 by at most
    // |D|_2 (|a|^2 + tr(K^-1)) / 2.
    const Eigen::Index m = dense.weights().size();
    const Real objective =
        dense.objective() + static_cast<Real>(m) * std::log(dense.scale());
    const Real rounding =
        roundingUnit(dense) * dense.covariance().trace() *
        (dense.weights().squaredNorm() +
         dense.solve(reference::Matrix::Identity(m, m)).trace()) /
        2;
    EXPECT_LE(std::abs(objective - report.objective), rounding);

    // The error of a central difference is of the order of the squared step
    // times a derivative two orders higher.
    const Real h = 1e-4L;
    const std::vector<double> Q = sample(40, 3).R;
    const reference::Matrix slopes = dense.meanSlopes(Q);
    for (int i = 0; i < 2; ++i) {
        SCOPED_TRACE(i == 0 ? "log signal variance" : "log length scale");
        reference::LogParameters up = w, down = w;
        (i == 0 ? up.signal_variance : up.length_scale) += h;
        (i == 0 ? down.signal_variance : down.length_scale) -= h;
        const reference::Posterior above = posterior(data, up, noise);
        const reference::Posterior below = posterior(data, down, noise);
        const Real slope = (above.objective() - below.objective()) / (2 * h);
        const Eigen::Matrix<Real, 2, 1> column =
            (above.objectiveGradient() - below.objectiveGradient()) / (2 * h);
        const reference::Vector change =
            (above.mean(Q) - below.mean(Q)) / (2 * h);
        const Real error = 100 * h * h;
        EXPECT_LE(std::abs(slope - gradient(i)), error * hessian.norm());
        EXPECT_LE((column - hessian.col(i)).norm(), error * hessian.norm());
        EXPECT_LE((change - slopes.col(i)).norm(), error * slopes.norm());
    }
}

}  // namespace
