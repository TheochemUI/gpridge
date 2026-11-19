// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "gpr/bo/LatticeBayesianCubature.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace gpr::bo {

namespace {

constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kVarianceRoundoffFactor = 128.0;
constexpr double kGolden = 0.6180339887498948482;

using Complex = std::complex<double>;

bool isPowerOfTwo(std::size_t n)
{
    return n != 0 && (n & (n - 1)) == 0;
}

/// exp(sign * 2 pi i k / n) with k reduced modulo n, so large indices do not
/// lose phase.
Complex unitRoot(long long k, long long n, double sign)
{
    k %= n;
    if (k < 0) {
        k += n;
    }
    // Reduce to the first octant by symmetry for accuracy.
    const double angle =
        2.0 * kPi * static_cast<double>(k) / static_cast<double>(n);
    return {std::cos(angle), sign * std::sin(angle)};
}

void radix2(std::vector<Complex>& data, double sign)
{
    const std::size_t n = data.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(data[i], data[j]);
        }
    }
    for (std::size_t length = 2; length <= n; length <<= 1) {
        const std::size_t half = length / 2;
        std::vector<Complex> twiddle(half);
        for (std::size_t k = 0; k < half; ++k) {
            twiddle[k] = unitRoot(static_cast<long long>(k),
                                  static_cast<long long>(length), sign);
        }
        for (std::size_t start = 0; start < n; start += length) {
            for (std::size_t k = 0; k < half; ++k) {
                const Complex even = data[start + k];
                const Complex odd = data[start + k + half] * twiddle[k];
                data[start + k] = even + odd;
                data[start + k + half] = even - odd;
            }
        }
    }
}

std::vector<Complex> bluestein(const std::vector<Complex>& input, double sign)
{
    const std::size_t n = input.size();
    std::size_t m = 1;
    while (m < 2 * n - 1) {
        m <<= 1;
    }
    const long long two_n = 2 * static_cast<long long>(n);
    std::vector<Complex> chirp(n);
    for (std::size_t j = 0; j < n; ++j) {
        const long long square =
            (static_cast<long long>(j) * static_cast<long long>(j)) % two_n;
        const double angle =
            kPi * static_cast<double>(square) / static_cast<double>(n);
        chirp[j] = {std::cos(angle), sign * std::sin(angle)};
    }
    std::vector<Complex> a(m, Complex(0.0, 0.0));
    std::vector<Complex> b(m, Complex(0.0, 0.0));
    for (std::size_t j = 0; j < n; ++j) {
        a[j] = input[j] * chirp[j];
        b[j] = std::conj(chirp[j]);
        if (j > 0) {
            b[m - j] = std::conj(chirp[j]);
        }
    }
    radix2(a, -1.0);
    radix2(b, -1.0);
    for (std::size_t i = 0; i < m; ++i) {
        a[i] *= b[i];
    }
    radix2(a, +1.0);
    std::vector<Complex> output(n);
    for (std::size_t k = 0; k < n; ++k) {
        output[k] = chirp[k] * a[k] / static_cast<double>(m);
    }
    return output;
}

double fractional(double t)
{
    return t - std::floor(t);
}

template <class Function>
double goldenMaximize(Function&& f, double low, double high, double tolerance)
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
    return fc > fd ? c : d;
}

}  // namespace

std::vector<Complex> discreteFourierTransform(std::vector<Complex> values,
                                              bool inverse)
{
    const std::size_t n = values.size();
    if (n == 0) {
        return values;
    }
    // Forward transform uses exp(-2 pi i jk/n); the inverse conjugates the
    // phase and divides by n.
    const double sign = inverse ? +1.0 : -1.0;
    std::vector<Complex> result;
    if (n == 1) {
        result = values;
    } else if (isPowerOfTwo(n)) {
        radix2(values, sign);
        result = std::move(values);
    } else {
        result = bluestein(values, sign);
    }
    if (inverse) {
        for (Complex& v: result) {
            v /= static_cast<double>(n);
        }
    }
    return result;
}

double LatticeBayesianCubature::omega(int order, double t)
{
    const double x = fractional(t);
    const double two_pi = 2.0 * kPi;
    switch (order) {
        case 1: {
            const double b2 = x * x - x + 1.0 / 6.0;
            return two_pi * two_pi / 2.0 * b2;
        }
        case 2: {
            const double x2 = x * x;
            const double b4 = x2 * x2 - 2.0 * x2 * x + x2 - 1.0 / 30.0;
            return -std::pow(two_pi, 4) / 24.0 * b4;
        }
        case 3: {
            const double x2 = x * x;
            const double x4 = x2 * x2;
            const double b6 =
                x4 * x2 - 3.0 * x4 * x + 2.5 * x4 - 0.5 * x2 + 1.0 / 42.0;
            return std::pow(two_pi, 6) / 720.0 * b6;
        }
        default:
            throw std::invalid_argument(
                "lattice kernel order must be 1, 2 or 3");
    }
}

double LatticeBayesianCubature::kernel(
    int order, const Eigen::Ref<const Eigen::VectorXd>& shape,
    const Eigen::Ref<const Eigen::VectorXd>& t)
{
    if (shape.size() != t.size()) {
        throw std::invalid_argument("shape and offset dimensions differ");
    }
    long double product = 1.0L;
    for (Eigen::Index d = 0; d < t.size(); ++d) {
        product *=
            1.0L + static_cast<long double>(shape[d]) * omega(order, t[d]);
    }
    return static_cast<double>(product);
}

LatticeBayesianCubature::LatticeBayesianCubature(
    long long n, std::vector<long long> generating_vector,
    Eigen::VectorXd shift, LatticeKernelSpec spec)
    : n_(n),
      generating_vector_(std::move(generating_vector)),
      shift_(std::move(shift)),
      spec_(std::move(spec))
{
    if (n_ < 1) {
        throw std::invalid_argument("lattice size must be positive");
    }
    const int d = dimension();
    if (d < 1 || spec_.shape.size() != d || shift_.size() != d) {
        throw std::invalid_argument(
            "generating vector, shape and shift must share a dimension");
    }
    if (spec_.order < 1 || spec_.order > 3) {
        throw std::invalid_argument("lattice kernel order must be 1, 2 or 3");
    }
    if (!(spec_.scale > 0.0) || !std::isfinite(spec_.scale) ||
        !(spec_.noise_variance >= 0.0) ||
        !std::isfinite(spec_.noise_variance) ||
        !(spec_.shape.array() > 0.0).all() || !spec_.shape.allFinite()) {
        throw std::invalid_argument(
            "scale and shape must be positive and noise non-negative");
    }
    for (Eigen::Index i = 0; i < shift_.size(); ++i) {
        if (!(shift_[i] >= 0.0 && shift_[i] < 1.0)) {
            throw std::invalid_argument("shift must lie in [0, 1)");
        }
    }
    column_ = Eigen::VectorXd(n_);
    Eigen::VectorXd offset(d);
    for (long long m = 0; m < n_; ++m) {
        for (int c = 0; c < d; ++c) {
            // Exact integer reduction of m z_c mod n.
            const long long residue = static_cast<long long>(
                (static_cast<__int128>(m) *
                 static_cast<__int128>(
                     generating_vector_[static_cast<std::size_t>(c)])) %
                n_);
            offset[c] = static_cast<double>(residue) / static_cast<double>(n_);
        }
        column_[m] = spec_.scale * kernel(spec_.order, spec_.shape, offset);
    }
    column_[0] += spec_.noise_variance;
    std::vector<Complex> transform(static_cast<std::size_t>(n_));
    for (long long m = 0; m < n_; ++m) {
        transform[static_cast<std::size_t>(m)] = column_[m];
    }
    transform = discreteFourierTransform(std::move(transform), false);
    eigenvalues_ = Eigen::VectorXd(n_);
    for (long long k = 0; k < n_; ++k) {
        eigenvalues_[k] = transform[static_cast<std::size_t>(k)].real();
    }
    if (!(eigenvalues_.minCoeff() > 0.0)) {
        throw std::runtime_error(
            "circulant Gram matrix is not positive definite (the lattice may "
            "repeat points; use a generating vector coprime to n)");
    }
}

Eigen::MatrixXd LatticeBayesianCubature::points() const
{
    const int d = dimension();
    Eigen::MatrixXd result(n_, d);
    for (long long i = 0; i < n_; ++i) {
        for (int c = 0; c < d; ++c) {
            const long long residue = static_cast<long long>(
                (static_cast<__int128>(i) *
                 static_cast<__int128>(
                     generating_vector_[static_cast<std::size_t>(c)])) %
                n_);
            result(i, c) = fractional(static_cast<double>(residue) /
                                          static_cast<double>(n_) +
                                      shift_[c]);
        }
    }
    return result;
}

Eigen::VectorXd LatticeBayesianCubature::solve(
    const Eigen::Ref<const Eigen::VectorXd>& b) const
{
    if (b.size() != n_) {
        throw std::invalid_argument("right-hand side has the wrong length");
    }
    std::vector<Complex> transform(static_cast<std::size_t>(n_));
    for (long long i = 0; i < n_; ++i) {
        transform[static_cast<std::size_t>(i)] = b[i];
    }
    transform = discreteFourierTransform(std::move(transform), false);
    for (long long k = 0; k < n_; ++k) {
        transform[static_cast<std::size_t>(k)] /= eigenvalues_[k];
    }
    transform = discreteFourierTransform(std::move(transform), true);
    Eigen::VectorXd result(n_);
    for (long long i = 0; i < n_; ++i) {
        result[i] = transform[static_cast<std::size_t>(i)].real();
    }
    return result;
}

LatticePosterior LatticeBayesianCubature::integrate(
    const Eigen::Ref<const Eigen::VectorXd>& values, bool constant_mean) const
{
    if (values.size() != n_) {
        throw std::invalid_argument("one value per node is required");
    }
    long double sum = 0.0L;
    for (Eigen::Index i = 0; i < values.size(); ++i) {
        sum += static_cast<long double>(values[i]);
    }
    const double total = static_cast<double>(sum);
    const double lambda0 = eigenvalues_[0];
    const double n = static_cast<double>(n_);
    LatticePosterior result;
    double raw = 0.0;
    double roundoff = 0.0;
    if (constant_mean) {
        result.mean = total / n;
        raw = lambda0 / n - spec_.scale;
        roundoff =
            kVarianceRoundoffFactor * kEpsilon * (lambda0 / n + spec_.scale);
    } else {
        result.mean = spec_.scale * total / lambda0;
        raw = spec_.scale - spec_.scale * spec_.scale * n / lambda0;
        roundoff = kVarianceRoundoffFactor * kEpsilon * spec_.scale;
    }
    if (raw < -roundoff) {
        throw std::runtime_error("posterior variance is materially negative");
    }
    result.variance = std::max(0.0, raw);
    return result;
}

double LatticeBayesianCubature::logMarginalLikelihood(
    const Eigen::Ref<const Eigen::VectorXd>& values, bool constant_mean) const
{
    if (values.size() != n_) {
        throw std::invalid_argument("one value per node is required");
    }
    std::vector<Complex> transform(static_cast<std::size_t>(n_));
    for (long long i = 0; i < n_; ++i) {
        transform[static_cast<std::size_t>(i)] = values[i];
    }
    transform = discreteFourierTransform(std::move(transform), false);
    const double n = static_cast<double>(n_);
    constexpr double log_two_pi = 1.8378770664093454836;
    long double quadratic = 0.0L;
    long double log_det = 0.0L;
    for (long long k = 0; k < n_; ++k) {
        if (constant_mean && k == 0) {
            continue;
        }
        quadratic += std::norm(transform[static_cast<std::size_t>(k)]) /
                     (n * eigenvalues_[k]);
        log_det += std::log(eigenvalues_[k]);
    }
    if (constant_mean) {
        return -0.5 *
               (static_cast<double>(quadratic) + static_cast<double>(log_det) +
                std::log(n) + (n - 1.0) * log_two_pi);
    }
    return -0.5 * (static_cast<double>(quadratic) +
                   static_cast<double>(log_det) + n * log_two_pi);
}

LatticePosterior LatticeBayesianCubature::predict(
    const Eigen::Ref<const Eigen::VectorXd>& x,
    const Eigen::Ref<const Eigen::VectorXd>& values, bool constant_mean) const
{
    const int d = dimension();
    if (x.size() != d || values.size() != n_) {
        throw std::invalid_argument("query or values have the wrong size");
    }
    const Eigen::MatrixXd nodes = points();
    Eigen::VectorXd k(n_);
    Eigen::VectorXd offset(d);
    for (long long i = 0; i < n_; ++i) {
        for (int c = 0; c < d; ++c) {
            offset[c] = x[c] - nodes(i, c);
        }
        k[i] = spec_.scale * kernel(spec_.order, spec_.shape, offset);
    }
    const Eigen::VectorXd u = solve(k);
    LatticePosterior result;
    result.mean = u.dot(values);
    double variance = spec_.scale * kernel(spec_.order, spec_.shape,
                                           Eigen::VectorXd::Zero(d)) -
                      k.dot(u);
    if (constant_mean) {
        const double residual = 1.0 - u.sum();
        const double precision = static_cast<double>(n_) / eigenvalues_[0];
        result.mean += residual * values.mean();
        variance += residual * residual / precision;
    }
    result.variance = std::max(0.0, variance);
    return result;
}

std::vector<long long> LatticeBayesianCubature::constructGeneratingVector(
    long long n, int order, const Eigen::Ref<const Eigen::VectorXd>& shape)
{
    if (n < 2 || shape.size() < 1) {
        throw std::invalid_argument("need n >= 2 and at least one coordinate");
    }
    std::vector<double> table(static_cast<std::size_t>(n));
    std::vector<long long> candidates;
    for (long long z = 1; z < n; ++z) {
        if (std::gcd(z, n) == 1) {
            candidates.push_back(z);
        }
    }
    std::vector<double> product(static_cast<std::size_t>(n), 1.0);
    std::vector<long long> vector;
    std::vector<double> factor(static_cast<std::size_t>(n));
    for (Eigen::Index d = 0; d < shape.size(); ++d) {
        for (long long m = 0; m < n; ++m) {
            table[static_cast<std::size_t>(m)] =
                1.0 + shape[d] * omega(order, static_cast<double>(m) /
                                                  static_cast<double>(n));
        }
        long long best = candidates.front();
        double best_error = std::numeric_limits<double>::infinity();
        const std::size_t limit = d == 0 ? 1 : candidates.size();
        for (std::size_t c = 0; c < limit; ++c) {
            const long long z = candidates[c];
            long double sum = 0.0L;
            for (long long i = 0; i < n; ++i) {
                const long long residue =
                    static_cast<long long>((static_cast<__int128>(i) * z) % n);
                sum += static_cast<long double>(
                           product[static_cast<std::size_t>(i)]) *
                       table[static_cast<std::size_t>(residue)];
            }
            const double error = static_cast<double>(sum / n) - 1.0;
            if (error < best_error) {
                best_error = error;
                best = z;
            }
        }
        for (long long i = 0; i < n; ++i) {
            const long long residue =
                static_cast<long long>((static_cast<__int128>(i) * best) % n);
            product[static_cast<std::size_t>(i)] *=
                table[static_cast<std::size_t>(residue)];
        }
        vector.push_back(best);
    }
    return vector;
}

LatticeKernelSpec LatticeBayesianCubature::fit(
    long long n, const std::vector<long long>& generating_vector,
    const Eigen::Ref<const Eigen::VectorXd>& values,
    const LatticeKernelSpec& initial, const LatticeFitConfig& config)
{
    if (values.size() != n) {
        throw std::invalid_argument("one value per node is required");
    }
    const double shape_factor =
        config.shape_range_factor > 0.0 ? config.shape_range_factor : 1.0e4;
    const double scale_factor =
        config.scale_range_factor > 0.0 ? config.scale_range_factor : 1.0e4;
    const double tolerance =
        config.log_tolerance > 0.0 ? config.log_tolerance : std::sqrt(kEpsilon);
    const double sweep_tolerance =
        config.sweep_tolerance > 0.0 ? config.sweep_tolerance : 1.0e-6;
    const double sample_mean = values.mean();
    const double sample_variance =
        (values.array() - sample_mean).square().sum() / static_cast<double>(n);
    if (!(sample_variance > 0.0)) {
        throw std::invalid_argument("the values are constant; nothing to fit");
    }
    Eigen::VectorXd zero_shift = Eigen::VectorXd::Zero(
        static_cast<Eigen::Index>(generating_vector.size()));
    // Under the flat prior on the mean only the amplitude a = scale * tau of
    // the non-constant modes is identified at leading order, so the search runs
    // over (log a, log tau) with shape = tau * initial.shape. Searching the
    // scale and the shape separately walks along the resulting ridge.
    auto objective = [&](double amplitude, double tau) {
        LatticeKernelSpec trial = initial;
        trial.scale = amplitude / tau;
        trial.shape = tau * initial.shape;
        try {
            const LatticeBayesianCubature model(n, generating_vector,
                                                zero_shift, trial);
            const double value =
                model.logMarginalLikelihood(values, config.constant_mean);
            return std::isfinite(value)
                       ? value
                       : -std::numeric_limits<double>::infinity();
        } catch (const std::exception&) {
            return -std::numeric_limits<double>::infinity();
        }
    };
    double amplitude = sample_variance;
    double tau = 1.0;
    const double log_amplitude_center = std::log(sample_variance);
    for (int sweep = 0; sweep < config.sweeps; ++sweep) {
        const double before = objective(amplitude, tau);
        amplitude = std::exp(goldenMaximize(
            [&](double x) { return objective(std::exp(x), tau); },
            log_amplitude_center - std::log(scale_factor),
            log_amplitude_center + std::log(scale_factor), tolerance));
        tau = std::exp(goldenMaximize(
            [&](double x) { return objective(amplitude, std::exp(x)); },
            -std::log(shape_factor), std::log(shape_factor), tolerance));
        if (objective(amplitude, tau) - before < sweep_tolerance) {
            break;
        }
    }
    const double scale = amplitude / tau;
    const double multiplier = tau;
    LatticeKernelSpec result = initial;
    result.scale = scale;
    result.shape = multiplier * initial.shape;
    return result;
}

}  // namespace gpr::bo
