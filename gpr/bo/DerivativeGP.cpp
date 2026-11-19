// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "gpr/bo/DerivativeGP.h"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "gpr/linalg/Backend.h"

namespace gpr::bo {

namespace {

constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
/// Variance roundoff allowance in units of eps times the terms that cancel.
/// The same factor bounds the error of a length-128 dot product in
/// BayesianQuadratureModel.
constexpr double kVarianceRoundoffFactor = 128.0;

double powerOfTwoInverseRoot(double diagonal)
{
    int exponent = 0;
    std::frexp(std::sqrt(diagonal), &exponent);
    return std::ldexp(1.0, -exponent);
}

bool isDerivative(const FunctionalTerm& term)
{
    return term.direction.size() > 0;
}

Eigen::VectorXd termBasis(const FunctionalTerm& term, DerivativeBasis basis,
                          int dimension)
{
    switch (basis) {
        case DerivativeBasis::None:
            return Eigen::VectorXd(0);
        case DerivativeBasis::Constant: {
            Eigen::VectorXd row(1);
            row[0] = isDerivative(term) ? 0.0 : 1.0;
            return row;
        }
        case DerivativeBasis::Affine: {
            Eigen::VectorXd row(1 + dimension);
            if (isDerivative(term)) {
                row[0] = 0.0;
                row.tail(dimension) = term.direction;
            } else {
                row[0] = 1.0;
                row.tail(dimension) = term.point;
            }
            return row;
        }
    }
    throw std::invalid_argument("unknown derivative basis");
}

void checkTerm(const FunctionalTerm& term, int dimension)
{
    if (term.point.size() != dimension) {
        throw std::invalid_argument("functional point has the wrong dimension");
    }
    if (term.direction.size() != 0 && term.direction.size() != dimension) {
        throw std::invalid_argument(
            "functional direction has the wrong dimension");
    }
}

}  // namespace

DerivativeGP::DerivativeGP(KernelEmbedding embedding, DerivativeBasis basis,
                           DerivativeGPConfig config)
    : embedding_(std::move(embedding)), basis_(basis), config_(config)
{
    if (config_.kappa_max != 0.0 &&
        (!(config_.kappa_max > 1.0) || !std::isfinite(config_.kappa_max))) {
        throw std::invalid_argument("kappa_max must exceed one");
    }
}

double DerivativeGP::termCovariance(const FunctionalTerm& a,
                                    const FunctionalTerm& b) const
{
    const bool da = isDerivative(a);
    const bool db = isDerivative(b);
    const KernelJet jet =
        embedding_.kernelJet(a.point, b.point, da || db, da && db);
    double value = jet.value;
    if (da && !db) {
        value = a.direction.dot(jet.gradient_x);
    } else if (!da && db) {
        // Stationarity: grad_y k = -grad_x k.
        value = -b.direction.dot(jet.gradient_x);
    } else if (da && db) {
        value = a.direction.dot(jet.cross_hessian * b.direction);
    }
    return a.coefficient * b.coefficient * value;
}

double DerivativeGP::covariance(const LinearFunctional& a,
                                const LinearFunctional& b) const
{
    const int dimension = embedding_.dimension();
    long double total = 0.0L;
    for (const FunctionalTerm& left: a) {
        checkTerm(left, dimension);
        for (const FunctionalTerm& right: b) {
            checkTerm(right, dimension);
            total += termCovariance(left, right);
        }
    }
    return static_cast<double>(total);
}

Eigen::VectorXd DerivativeGP::basisValues(const LinearFunctional& f) const
{
    const int dimension = embedding_.dimension();
    Eigen::Index width = 0;
    if (basis_ == DerivativeBasis::Constant) {
        width = 1;
    } else if (basis_ == DerivativeBasis::Affine) {
        width = 1 + dimension;
    }
    Eigen::VectorXd values = Eigen::VectorXd::Zero(width);
    for (const FunctionalTerm& term: f) {
        checkTerm(term, dimension);
        values += term.coefficient * termBasis(term, basis_, dimension);
    }
    return values;
}

FunctionalVectors DerivativeGP::vectors(const LinearFunctional& f) const
{
    if (size() == 0) {
        throw std::logic_error("DerivativeGP has no observations");
    }
    const int dimension = embedding_.dimension();
    FunctionalVectors result;
    result.covariance = Eigen::VectorXd::Zero(size());
    for (const FunctionalTerm& term: f) {
        checkTerm(term, dimension);
        for (Eigen::Index i = 0; i < size(); ++i) {
            FunctionalTerm datum;
            datum.point = observations_[static_cast<std::size_t>(i)].point;
            datum.direction =
                observations_[static_cast<std::size_t>(i)].direction;
            result.covariance[i] += termCovariance(term, datum);
        }
    }
    result.basis = basisValues(f);
    return result;
}

void DerivativeGP::setObservations(
    std::vector<DerivativeObservation> observations)
{
    if (observations.empty()) {
        throw std::invalid_argument("DerivativeGP needs at least one datum");
    }
    const int dimension = embedding_.dimension();
    for (const DerivativeObservation& datum: observations) {
        if (datum.point.size() != dimension) {
            throw std::invalid_argument("datum point has the wrong dimension");
        }
        if (datum.direction.size() != 0 &&
            datum.direction.size() != dimension) {
            throw std::invalid_argument(
                "datum direction has the wrong dimension");
        }
        if (!(datum.noise_variance >= 0.0) ||
            !std::isfinite(datum.noise_variance) ||
            !std::isfinite(datum.value)) {
            throw std::invalid_argument(
                "datum value and noise variance must be finite and "
                "non-negative");
        }
    }
    observations_ = std::move(observations);
    factor();
}

void DerivativeGP::factor()
{
    const Eigen::Index n = size();
    const int dimension = embedding_.dimension();
    gram_ = Eigen::MatrixXd::Zero(n, n);
    values_ = Eigen::VectorXd(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const DerivativeObservation& left =
            observations_[static_cast<std::size_t>(i)];
        values_[i] = left.value;
        FunctionalTerm a;
        a.point = left.point;
        a.direction = left.direction;
        for (Eigen::Index j = i; j < n; ++j) {
            const DerivativeObservation& right =
                observations_[static_cast<std::size_t>(j)];
            FunctionalTerm b;
            b.point = right.point;
            b.direction = right.direction;
            const double value = termCovariance(a, b);
            gram_(i, j) = value;
            gram_(j, i) = value;
        }
        gram_(i, i) += left.noise_variance;
    }

    scale_ = Eigen::VectorXd(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (!(gram_(i, i) > 0.0) || !std::isfinite(gram_(i, i))) {
            throw std::runtime_error(
                "datum prior variance must be positive and finite");
        }
        scale_[i] = powerOfTwoInverseRoot(gram_(i, i));
    }
    Eigen::MatrixXd scaled = scale_.asDiagonal() * gram_ * scale_.asDiagonal();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(
        scaled, Eigen::EigenvaluesOnly);
    if (eigensolver.info() != Eigen::Success) {
        throw std::runtime_error("covariance eigensolver failed");
    }
    const double smallest = eigensolver.eigenvalues()[0];
    const double largest = eigensolver.eigenvalues()[n - 1];
    const double limit =
        config_.kappa_max > 0.0
            ? config_.kappa_max
            : std::pow(static_cast<double>(n) * kEpsilon, -2.0 / 3.0);
    nugget_ = std::max(0.0, (largest - limit * smallest) / (limit - 1.0));
    scaled.diagonal().array() += nugget_;
    condition_ =
        (largest + nugget_) /
        std::max(smallest + nugget_, std::numeric_limits<double>::min());
    if (!gpr::linalg::cholesky(scaled, factor_)) {
        throw std::runtime_error("covariance Cholesky factorization failed");
    }

    Eigen::MatrixXd full(n, 0);
    if (basis_ != DerivativeBasis::None) {
        const Eigen::Index width =
            basis_ == DerivativeBasis::Constant ? 1 : 1 + dimension;
        full = Eigen::MatrixXd(n, width);
        for (Eigen::Index i = 0; i < n; ++i) {
            FunctionalTerm term;
            term.point = observations_[static_cast<std::size_t>(i)].point;
            term.direction =
                observations_[static_cast<std::size_t>(i)].direction;
            full.row(i) = termBasis(term, basis_, dimension).transpose();
        }
    }
    std::vector<int> active;
    for (Eigen::Index column = 0; column < full.cols(); ++column) {
        if (full.col(column).cwiseAbs().maxCoeff() > 0.0) {
            active.push_back(static_cast<int>(column));
        }
    }
    basis_columns_ = Eigen::VectorXi(static_cast<Eigen::Index>(active.size()));
    basis_data_ = Eigen::MatrixXd(n, basis_columns_.size());
    for (Eigen::Index k = 0; k < basis_columns_.size(); ++k) {
        basis_columns_[k] = active[static_cast<std::size_t>(k)];
        basis_data_.col(k) = full.col(basis_columns_[k]);
    }

    precision_values_ = solveGram(values_);
    if (basis_columns_.size() > 0) {
        solved_basis_ = solveGram(basis_data_);
        basis_precision_ = basis_data_.transpose() * solved_basis_;
        basis_precision_ =
            0.5 * (basis_precision_ + basis_precision_.transpose());
        if (!gpr::linalg::cholesky(basis_precision_, basis_precision_factor_)) {
            throw std::runtime_error(
                "the basis is not identified by the data (add value data or "
                "more distinct points)");
        }
        const Eigen::VectorXd rhs = basis_data_.transpose() * precision_values_;
        basis_coefficients_ = gpr::linalg::back_solve(
            basis_precision_factor_,
            gpr::linalg::forward_solve(basis_precision_factor_, rhs));
    } else {
        solved_basis_ = Eigen::MatrixXd(n, 0);
        basis_precision_ = Eigen::MatrixXd(0, 0);
        basis_precision_factor_ = Eigen::MatrixXd(0, 0);
        basis_coefficients_ = Eigen::VectorXd(0);
    }
}

Eigen::VectorXd DerivativeGP::solveGram(const Eigen::VectorXd& v) const
{
    const Eigen::VectorXd scaled = scale_.cwiseProduct(v);
    const Eigen::VectorXd solved = gpr::linalg::back_solve(
        factor_, gpr::linalg::forward_solve(factor_, scaled));
    return scale_.cwiseProduct(solved);
}

Eigen::MatrixXd DerivativeGP::solveGram(const Eigen::MatrixXd& m) const
{
    const Eigen::MatrixXd scaled = scale_.asDiagonal() * m;
    const Eigen::MatrixXd solved = gpr::linalg::back_solve_mat(
        factor_, gpr::linalg::forward_solve_mat(factor_, scaled));
    return scale_.asDiagonal() * solved;
}

FunctionalPosterior DerivativeGP::infer(const FunctionalVectors& f,
                                        double prior_variance) const
{
    if (size() == 0) {
        throw std::logic_error("DerivativeGP has no observations");
    }
    if (f.covariance.size() != size()) {
        throw std::invalid_argument("functional covariance has the wrong size");
    }
    FunctionalPosterior result;
    result.prior_variance = prior_variance;
    const Eigen::VectorXd base_weights = solveGram(f.covariance);
    long double explained = 0.0L;
    for (Eigen::Index i = 0; i < size(); ++i) {
        explained += static_cast<long double>(f.covariance[i]) *
                     static_cast<long double>(base_weights[i]);
    }
    result.explained_variance = static_cast<double>(explained);
    result.weights = base_weights;

    const Eigen::Index active = basis_columns_.size();
    Eigen::VectorXd residual(active);
    const Eigen::Index full_width = f.basis.size();
    for (Eigen::Index column = 0; column < full_width; ++column) {
        bool is_active = false;
        for (Eigen::Index k = 0; k < active; ++k) {
            is_active = is_active || basis_columns_[k] == column;
        }
        if (!is_active && f.basis[column] != 0.0) {
            throw std::runtime_error(
                "the functional depends on a basis function the data cannot "
                "identify (add value data)");
        }
    }
    if (active > 0) {
        for (Eigen::Index k = 0; k < active; ++k) {
            residual[k] = f.basis[basis_columns_[k]];
        }
        residual -= solved_basis_.transpose() * f.covariance;
        const Eigen::VectorXd coefficient = gpr::linalg::back_solve(
            basis_precision_factor_,
            gpr::linalg::forward_solve(basis_precision_factor_, residual));
        result.basis_variance = residual.dot(coefficient);
        result.weights += solved_basis_ * coefficient;
    }

    long double mean = 0.0L;
    for (Eigen::Index i = 0; i < size(); ++i) {
        mean += static_cast<long double>(result.weights[i]) *
                static_cast<long double>(values_[i]);
    }
    result.mean = static_cast<double>(mean);
    const double raw =
        prior_variance - result.explained_variance + result.basis_variance;
    const double roundoff = kVarianceRoundoffFactor * kEpsilon *
                            (std::abs(prior_variance) +
                             result.explained_variance + result.basis_variance);
    if (raw < -roundoff) {
        throw std::runtime_error("posterior variance is materially negative");
    }
    result.variance = std::max(0.0, raw);
    return result;
}

double DerivativeGP::posteriorCovariance(const FunctionalVectors& a,
                                         const FunctionalVectors& b,
                                         double prior_covariance) const
{
    const Eigen::VectorXd left = solveGram(a.covariance);
    double value = prior_covariance - left.dot(b.covariance);
    const Eigen::Index active = basis_columns_.size();
    if (active > 0) {
        Eigen::VectorXd ra(active);
        Eigen::VectorXd rb(active);
        for (Eigen::Index k = 0; k < active; ++k) {
            ra[k] = a.basis[basis_columns_[k]];
            rb[k] = b.basis[basis_columns_[k]];
        }
        ra -= solved_basis_.transpose() * a.covariance;
        rb -= solved_basis_.transpose() * b.covariance;
        const Eigen::VectorXd solved = gpr::linalg::back_solve(
            basis_precision_factor_,
            gpr::linalg::forward_solve(basis_precision_factor_, rb));
        value += ra.dot(solved);
    }
    return value;
}

FunctionalPosterior DerivativeGP::infer(const LinearFunctional& f) const
{
    return infer(vectors(f), covariance(f, f));
}

double DerivativeGP::logMarginalLikelihood() const
{
    if (size() == 0) {
        throw std::logic_error("DerivativeGP has no observations");
    }
    const Eigen::Index n = size();
    const Eigen::Index active = basis_columns_.size();
    double quadratic = values_.dot(precision_values_);
    if (active > 0) {
        const Eigen::VectorXd rhs = basis_data_.transpose() * precision_values_;
        quadratic -= rhs.dot(basis_coefficients_);
    }
    // log |G| = log |S G S| - 2 sum log s_i; the factor holds S G S + nugget.
    double log_det = gpr::linalg::log_det_cholesky(factor_);
    log_det = 2.0 * log_det;
    log_det -= 2.0 * scale_.array().log().sum();
    double log_basis = 0.0;
    if (active > 0) {
        log_basis =
            2.0 * gpr::linalg::log_det_cholesky(basis_precision_factor_);
    }
    constexpr double log_two_pi = 1.8378770664093454836;
    return -0.5 * quadratic - 0.5 * log_det - 0.5 * log_basis -
           0.5 * static_cast<double>(n - active) * log_two_pi;
}

DerivativeGP::LeaveOneOut DerivativeGP::leaveOneOut() const
{
    const Eigen::Index n = size();
    const Eigen::Index active = basis_columns_.size();
    Eigen::MatrixXd regularized = scale_.cwiseInverse().asDiagonal() *
                                  (factor_ * factor_.transpose()) *
                                  scale_.cwiseInverse().asDiagonal();
    Eigen::MatrixXd augmented = Eigen::MatrixXd::Zero(n + active, n + active);
    augmented.topLeftCorner(n, n) = regularized;
    augmented.topRightCorner(n, active) = basis_data_;
    augmented.bottomLeftCorner(active, n) = basis_data_.transpose();
    Eigen::PartialPivLU<Eigen::MatrixXd> lu(augmented);
    const Eigen::MatrixXd inverse = lu.inverse();
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n + active);
    rhs.head(n) = values_;
    const Eigen::VectorXd solution = inverse * rhs;
    LeaveOneOut result;
    result.residual = Eigen::VectorXd(n);
    result.variance = Eigen::VectorXd(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        result.residual[i] = solution[i] / inverse(i, i);
        result.variance[i] = 1.0 / inverse(i, i);
    }
    return result;
}

namespace {

constexpr double kGolden = 0.6180339887498948482;

struct SearchState {
    EmbeddingKernel kernel;
    double mixture_abs_tol;
    DerivativeBasis basis;
    DerivativeGPConfig config;
    const std::vector<DerivativeObservation>* data;
};

double objective(const SearchState& state, double variance,
                 const Eigen::VectorXd& lengthscales)
{
    KernelEmbeddingSpec spec;
    spec.kernel = state.kernel;
    spec.variance = variance;
    spec.lengthscales = lengthscales;
    spec.mixture_abs_tol = state.mixture_abs_tol;
    try {
        DerivativeGP gp(KernelEmbedding(spec), state.basis, state.config);
        gp.setObservations(*state.data);
        const double value = gp.logMarginalLikelihood();
        return std::isfinite(value) ? value
                                    : -std::numeric_limits<double>::infinity();
    } catch (const std::exception&) {
        return -std::numeric_limits<double>::infinity();
    }
}

template <class Function>
double goldenMaximize(Function&& f, double low, double high, double tolerance,
                      double* best_value)
{
    double a = low;
    double b = high;
    double c = b - kGolden * (b - a);
    double d = a + kGolden * (b - a);
    double fc = f(c);
    double fd = f(d);
    while (b - a > tolerance) {
        if (fc > fd) {
            b = d;
            d = c;
            fd = fc;
            c = b - kGolden * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + kGolden * (b - a);
            fd = f(d);
        }
    }
    const double x = fc > fd ? c : d;
    *best_value = std::max(fc, fd);
    return x;
}

}  // namespace

KernelEmbeddingSpec fitDerivativeGP(
    const KernelEmbeddingSpec& initial, DerivativeBasis basis,
    const std::vector<DerivativeObservation>& observations,
    const DerivativeGPFitConfig& fit, DerivativeGPConfig config)
{
    if (observations.empty()) {
        throw std::invalid_argument("fitDerivativeGP needs data");
    }
    const double range_factor =
        fit.lengthscale_range_factor > 0.0 ? fit.lengthscale_range_factor : 8.0;
    const double variance_factor =
        fit.variance_range_factor > 0.0 ? fit.variance_range_factor : 1.0e4;
    const double log_tolerance =
        fit.log_tolerance > 0.0 ? fit.log_tolerance : std::sqrt(kEpsilon);
    const double sweep_tolerance =
        fit.sweep_tolerance > 0.0 ? fit.sweep_tolerance : 1.0e-6;

    double spacing = std::numeric_limits<double>::infinity();
    double diameter = 0.0;
    for (std::size_t i = 0; i < observations.size(); ++i) {
        for (std::size_t j = i + 1; j < observations.size(); ++j) {
            const double distance =
                (observations[i].point - observations[j].point).norm();
            diameter = std::max(diameter, distance);
            if (distance > 0.0) {
                spacing = std::min(spacing, distance);
            }
        }
    }
    if (!(diameter > 0.0)) {
        throw std::invalid_argument(
            "fitDerivativeGP needs at least two distinct points");
    }
    const double log_lower = std::log(spacing);
    const double log_upper = std::log(range_factor * diameter);

    SearchState state{initial.kernel, initial.mixture_abs_tol, basis, config,
                      &observations};
    double variance = initial.variance;
    Eigen::VectorXd lengthscales = initial.lengthscales;
    const double variance_center = std::log(initial.variance);
    const double variance_half = std::log(variance_factor);

    double current = objective(state, variance, lengthscales);
    for (int sweep = 0; sweep < fit.max_sweeps; ++sweep) {
        const double before = current;
        if (fit.fit_variance) {
            double best = 0.0;
            const double x = goldenMaximize(
                [&](double log_variance) {
                    return objective(state, std::exp(log_variance),
                                     lengthscales);
                },
                variance_center - variance_half,
                variance_center + variance_half, log_tolerance, &best);
            if (best >= current) {
                variance = std::exp(x);
                current = best;
            }
        }
        if (fit.fit_lengthscales) {
            if (fit.isotropic) {
                double best = 0.0;
                const double x = goldenMaximize(
                    [&](double log_length) {
                        return objective(
                            state, variance,
                            Eigen::VectorXd::Constant(lengthscales.size(),
                                                      std::exp(log_length)));
                    },
                    log_lower, log_upper, log_tolerance, &best);
                if (best >= current) {
                    lengthscales.setConstant(std::exp(x));
                    current = best;
                }
            } else {
                for (Eigen::Index axis = 0; axis < lengthscales.size();
                     ++axis) {
                    double best = 0.0;
                    const double x = goldenMaximize(
                        [&](double log_length) {
                            Eigen::VectorXd trial = lengthscales;
                            trial[axis] = std::exp(log_length);
                            return objective(state, variance, trial);
                        },
                        log_lower, log_upper, log_tolerance, &best);
                    if (best >= current) {
                        lengthscales[axis] = std::exp(x);
                        current = best;
                    }
                }
            }
        }
        if (current - before < sweep_tolerance) {
            break;
        }
    }
    if (!std::isfinite(current)) {
        throw std::runtime_error("no finite marginal likelihood in the search");
    }
    KernelEmbeddingSpec result = initial;
    result.variance = variance;
    result.lengthscales = lengthscales;
    return result;
}

}  // namespace gpr::bo
