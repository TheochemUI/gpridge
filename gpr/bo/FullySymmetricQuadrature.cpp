// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "gpr/bo/FullySymmetricQuadrature.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

#include "gpr/linalg/Backend.h"

namespace gpr::bo {

namespace {

constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
constexpr double kVarianceRoundoffFactor = 128.0;

double powerOfTwoInverseRoot(double diagonal)
{
    int exponent = 0;
    std::frexp(std::sqrt(diagonal), &exponent);
    return std::ldexp(1.0, -exponent);
}

/// Canonical representative: absolute values, sorted in decreasing order for
/// the full group and left in place for sign changes.
Eigen::VectorXd canonical(const Eigen::VectorXd& generator,
                          NodeSymmetry symmetry)
{
    Eigen::VectorXd result = generator.cwiseAbs();
    if (symmetry == NodeSymmetry::FullySymmetric) {
        std::sort(result.data(), result.data() + result.size(),
                  std::greater<double>());
    }
    return result;
}

void forEachOrbitPoint(const Eigen::VectorXd& representative,
                       NodeSymmetry symmetry,
                       const std::function<void(const Eigen::VectorXd&)>& visit)
{
    const Eigen::Index dimension = representative.size();
    std::vector<double> arrangement(representative.data(),
                                    representative.data() + dimension);
    Eigen::VectorXd point(dimension);
    auto visitSigns = [&]() {
        std::vector<Eigen::Index> nonzero;
        for (Eigen::Index i = 0; i < dimension; ++i) {
            if (arrangement[static_cast<std::size_t>(i)] != 0.0) {
                nonzero.push_back(i);
            }
        }
        const unsigned long long patterns = 1ULL << nonzero.size();
        for (unsigned long long mask = 0; mask < patterns; ++mask) {
            for (Eigen::Index i = 0; i < dimension; ++i) {
                point[i] = arrangement[static_cast<std::size_t>(i)];
            }
            for (std::size_t bit = 0; bit < nonzero.size(); ++bit) {
                if ((mask >> bit) & 1ULL) {
                    point[nonzero[bit]] = -point[nonzero[bit]];
                }
            }
            visit(point);
        }
    };
    if (symmetry == NodeSymmetry::FullySymmetric) {
        std::sort(arrangement.begin(), arrangement.end());
        do {
            visitSigns();
        } while (std::next_permutation(arrangement.begin(), arrangement.end()));
    } else {
        visitSigns();
    }
}

}  // namespace

long long FullySymmetricQuadrature::orbitSize(
    const Eigen::Ref<const Eigen::VectorXd>& generator, NodeSymmetry symmetry)
{
    const Eigen::VectorXd a = canonical(generator, symmetry);
    long double size = 1.0L;
    Eigen::Index nonzero = 0;
    for (Eigen::Index i = 0; i < a.size(); ++i) {
        nonzero += a[i] != 0.0 ? 1 : 0;
    }
    size = std::ldexp(1.0L, static_cast<int>(nonzero));
    if (symmetry == NodeSymmetry::FullySymmetric) {
        // D! / prod m_i!, built as a product of binomials so every partial
        // value stays an integer.
        Eigen::Index remaining = a.size();
        Eigen::Index start = 0;
        while (start < a.size()) {
            Eigen::Index end = start;
            while (end < a.size() && a[end] == a[start]) {
                ++end;
            }
            const Eigen::Index multiplicity = end - start;
            long double binomial = 1.0L;
            for (Eigen::Index k = 1; k <= multiplicity; ++k) {
                binomial =
                    binomial *
                    static_cast<long double>(remaining - multiplicity + k) /
                    static_cast<long double>(k);
            }
            size *= std::round(binomial);
            remaining -= multiplicity;
            start = end;
        }
    }
    if (size >
        static_cast<long double>(std::numeric_limits<long long>::max())) {
        throw std::overflow_error("orbit size overflows");
    }
    return static_cast<long long>(std::llround(size));
}

Eigen::MatrixXd FullySymmetricQuadrature::orbit(
    const Eigen::Ref<const Eigen::VectorXd>& generator, NodeSymmetry symmetry)
{
    const Eigen::VectorXd representative = canonical(generator, symmetry);
    const long long size = orbitSize(generator, symmetry);
    Eigen::MatrixXd points(size, generator.size());
    Eigen::Index row = 0;
    forEachOrbitPoint(representative, symmetry,
                      [&](const Eigen::VectorXd& point) {
                          points.row(row++) = point.transpose();
                      });
    return points;
}

std::vector<Eigen::VectorXd> FullySymmetricQuadrature::generatorSet(
    int dimension, const Eigen::Ref<const Eigen::VectorXd>& positions,
    int max_sum)
{
    if (dimension < 1 || max_sum < 0 || positions.size() < 1) {
        throw std::invalid_argument("invalid generator set request");
    }
    std::vector<Eigen::VectorXd> result;
    std::vector<int> indices(static_cast<std::size_t>(dimension), 0);
    const int highest = static_cast<int>(positions.size()) - 1;
    std::function<void(int, int, int)> recurse = [&](int slot, int cap,
                                                     int budget) {
        if (slot == dimension) {
            Eigen::VectorXd generator(dimension);
            for (int i = 0; i < dimension; ++i) {
                generator[i] = positions[indices[static_cast<std::size_t>(i)]];
            }
            result.push_back(generator);
            return;
        }
        for (int index = 0; index <= std::min({cap, budget, highest});
             ++index) {
            indices[static_cast<std::size_t>(slot)] = index;
            recurse(slot + 1, index, budget - index);
        }
    };
    recurse(0, highest, max_sum);
    return result;
}

void FullySymmetricQuadrature::validate(NodeSymmetry symmetry) const
{
    const int d = embedding_.dimension();
    if (measure_.dimension() != d) {
        throw std::invalid_argument("measure and kernel dimensions differ");
    }
    const Eigen::VectorXd& ell = embedding_.spec().lengthscales;
    if (symmetry == NodeSymmetry::FullySymmetric &&
        (ell.maxCoeff() != ell.minCoeff())) {
        throw std::invalid_argument(
            "permutation symmetry needs equal lengthscales");
    }
    if (measure_.isBox()) {
        const Eigen::VectorXd centre = measure_.lower + measure_.upper;
        if (centre.cwiseAbs().maxCoeff() >
            kEpsilon * measure_.upper.cwiseAbs().maxCoeff()) {
            throw std::invalid_argument("box measure must be centred at zero");
        }
        const Eigen::VectorXd width = measure_.upper - measure_.lower;
        if (symmetry == NodeSymmetry::FullySymmetric &&
            width.maxCoeff() != width.minCoeff()) {
            throw std::invalid_argument(
                "permutation symmetry needs a cube, not a box");
        }
    } else {
        if (measure_.mean.cwiseAbs().maxCoeff() != 0.0) {
            throw std::invalid_argument(
                "Gaussian measure must have zero mean for sign symmetry");
        }
        if (!measure_.covarianceIsDiagonal()) {
            throw std::invalid_argument(
                "Gaussian measure must have a diagonal covariance");
        }
        const Eigen::VectorXd variances = measure_.covariance.diagonal();
        if (symmetry == NodeSymmetry::FullySymmetric &&
            variances.maxCoeff() != variances.minCoeff()) {
            throw std::invalid_argument(
                "permutation symmetry needs equal variances");
        }
    }
}

FullySymmetricQuadrature::FullySymmetricQuadrature(
    KernelEmbedding embedding, EmbeddingMeasure measure, NodeSymmetry symmetry,
    const std::vector<Eigen::VectorXd>& generators, FullySymmetricConfig config)
    : embedding_(std::move(embedding)),
      measure_(std::move(measure)),
      symmetry_(symmetry),
      config_(config)
{
    validate(symmetry);
    if (generators.empty()) {
        throw std::invalid_argument("at least one generator is required");
    }
    if (config_.kappa_max != 0.0 &&
        (!(config_.kappa_max > 1.0) || !std::isfinite(config_.kappa_max))) {
        throw std::invalid_argument("kappa_max must exceed one");
    }
    const int d = embedding_.dimension();
    for (const Eigen::VectorXd& generator: generators) {
        if (generator.size() != d || !generator.allFinite()) {
            throw std::invalid_argument(
                "generator must be a finite vector of the model dimension");
        }
        Eigen::VectorXd representative = canonical(generator, symmetry);
        for (const Eigen::VectorXd& other: generators_) {
            if (other == representative) {
                throw std::invalid_argument(
                    "two generators have the same orbit");
            }
        }
        generators_.push_back(std::move(representative));
    }
    long long total = 0;
    for (const Eigen::VectorXd& representative: generators_) {
        const long long size = orbitSize(representative, symmetry);
        orbit_sizes_.push_back(size);
        total += size;
        if (total > config_.max_nodes) {
            throw std::length_error(
                "the generators exceed max_nodes; raise it or reduce the rule");
        }
    }
    node_count_ = static_cast<Eigen::Index>(total);

    const Eigen::Index count = orbitCount();
    Eigen::MatrixXd compressed(count, count);
    compressed_mean_ = Eigen::VectorXd(count);
    compressed_basis_ = Eigen::VectorXd(count);
    for (Eigen::Index l = 0; l < count; ++l) {
        const auto column = static_cast<std::size_t>(l);
        std::vector<long double> sums(static_cast<std::size_t>(count), 0.0L);
        forEachOrbitPoint(
            generators_[column], symmetry, [&](const Eigen::VectorXd& y) {
                for (Eigen::Index j = 0; j < count; ++j) {
                    sums[static_cast<std::size_t>(j)] += embedding_.kernel(
                        generators_[static_cast<std::size_t>(j)], y);
                }
            });
        for (Eigen::Index j = 0; j < count; ++j) {
            compressed(j, l) =
                std::sqrt(static_cast<double>(
                              orbit_sizes_[static_cast<std::size_t>(j)]) /
                          static_cast<double>(orbit_sizes_[column])) *
                static_cast<double>(sums[static_cast<std::size_t>(j)]);
        }
    }
    const Eigen::MatrixXd symmetric =
        0.5 * (compressed + compressed.transpose());
    compressed = symmetric;
    for (Eigen::Index j = 0; j < count; ++j) {
        const double root = std::sqrt(
            static_cast<double>(orbit_sizes_[static_cast<std::size_t>(j)]));
        compressed_mean_[j] =
            root * embedding_
                       .kernelMean(measure_,
                                   generators_[static_cast<std::size_t>(j)],
                                   false)
                       .value;
        compressed_basis_[j] = root;
    }
    prior_variance_ = embedding_.doubleIntegral(measure_);

    Eigen::VectorXd scale(count);
    for (Eigen::Index j = 0; j < count; ++j) {
        if (!(compressed(j, j) > 0.0)) {
            throw std::runtime_error(
                "compressed Gram diagonal must be positive");
        }
        scale[j] = powerOfTwoInverseRoot(compressed(j, j));
    }
    Eigen::MatrixXd scaled =
        scale.asDiagonal() * compressed * scale.asDiagonal();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(
        scaled, Eigen::EigenvaluesOnly);
    if (eigensolver.info() != Eigen::Success) {
        throw std::runtime_error("compressed Gram eigensolver failed");
    }
    const double smallest = eigensolver.eigenvalues()[0];
    const double largest = eigensolver.eigenvalues()[count - 1];
    const double limit =
        config_.kappa_max > 0.0
            ? config_.kappa_max
            : std::pow(static_cast<double>(count) * kEpsilon, -2.0 / 3.0);
    nugget_ = std::max(0.0, (largest - limit * smallest) / (limit - 1.0));
    scaled.diagonal().array() += nugget_;
    condition_ =
        (largest + nugget_) /
        std::max(smallest + nugget_, std::numeric_limits<double>::min());
    Eigen::MatrixXd factor;
    if (!gpr::linalg::cholesky(scaled, factor)) {
        throw std::runtime_error("compressed Gram Cholesky failed");
    }
    compressed_factor_ = std::move(factor);
    compressed_scale_ = std::move(scale);
}

Eigen::MatrixXd FullySymmetricQuadrature::nodes() const
{
    Eigen::MatrixXd result(node_count_, dimension());
    Eigen::Index row = 0;
    for (const Eigen::VectorXd& representative: generators_) {
        forEachOrbitPoint(representative, symmetry_,
                          [&](const Eigen::VectorXd& point) {
                              result.row(row++) = point.transpose();
                          });
    }
    return result;
}

std::vector<Eigen::Index> FullySymmetricQuadrature::orbitOffsets() const
{
    std::vector<Eigen::Index> offsets{0};
    for (const long long size: orbit_sizes_) {
        offsets.push_back(offsets.back() + static_cast<Eigen::Index>(size));
    }
    return offsets;
}

SymmetricIntegral FullySymmetricQuadrature::integrateOrbitSums(
    const Eigen::Ref<const Eigen::VectorXd>& orbit_sums) const
{
    const Eigen::Index count = orbitCount();
    if (orbit_sums.size() != count) {
        throw std::invalid_argument("one orbit sum per orbit is required");
    }
    const Eigen::MatrixXd& factor = compressed_factor_;
    const Eigen::VectorXd& scale = compressed_scale_;
    auto solve = [&](const Eigen::VectorXd& v) {
        const Eigen::VectorXd scaled = scale.cwiseProduct(v);
        return Eigen::VectorXd(scale.cwiseProduct(gpr::linalg::back_solve(
            factor, gpr::linalg::forward_solve(factor, scaled))));
    };
    SymmetricIntegral result;
    result.prior_variance = prior_variance_;
    Eigen::VectorXd coefficients = solve(compressed_mean_);
    long double explained = 0.0L;
    for (Eigen::Index j = 0; j < count; ++j) {
        explained += static_cast<long double>(compressed_mean_[j]) *
                     static_cast<long double>(coefficients[j]);
    }
    result.explained_variance = static_cast<double>(explained);
    if (config_.constant_basis) {
        const Eigen::VectorXd solved_basis = solve(compressed_basis_);
        const double precision = compressed_basis_.dot(solved_basis);
        const double residual =
            measure_.mass() - compressed_basis_.dot(coefficients);
        result.basis_variance = residual * residual / precision;
        coefficients += (residual / precision) * solved_basis;
    }
    result.orbit_weights = Eigen::VectorXd(count);
    long double mean = 0.0L;
    for (Eigen::Index j = 0; j < count; ++j) {
        const double root = std::sqrt(
            static_cast<double>(orbit_sizes_[static_cast<std::size_t>(j)]));
        result.orbit_weights[j] = coefficients[j] / root;
        mean += static_cast<long double>(result.orbit_weights[j]) *
                static_cast<long double>(orbit_sums[j]);
    }
    result.mean = static_cast<double>(mean);
    const double raw =
        prior_variance_ - result.explained_variance + result.basis_variance;
    const double roundoff =
        kVarianceRoundoffFactor * kEpsilon *
        (prior_variance_ + result.explained_variance + result.basis_variance);
    if (raw < -roundoff) {
        throw std::runtime_error("posterior variance is materially negative");
    }
    result.variance = std::max(0.0, raw);
    return result;
}

SymmetricIntegral FullySymmetricQuadrature::integrate(
    const Eigen::Ref<const Eigen::VectorXd>& values) const
{
    if (values.size() != node_count_) {
        throw std::invalid_argument("one value per node is required");
    }
    const std::vector<Eigen::Index> offsets = orbitOffsets();
    Eigen::VectorXd sums(orbitCount());
    for (Eigen::Index j = 0; j < orbitCount(); ++j) {
        long double total = 0.0L;
        for (Eigen::Index i = offsets[static_cast<std::size_t>(j)];
             i < offsets[static_cast<std::size_t>(j) + 1]; ++i) {
            total += static_cast<long double>(values[i]);
        }
        sums[j] = static_cast<double>(total);
    }
    return integrateOrbitSums(sums);
}

Eigen::VectorXd FullySymmetricQuadrature::nodeWeights() const
{
    const SymmetricIntegral unit =
        integrateOrbitSums(Eigen::VectorXd::Zero(orbitCount()));
    Eigen::VectorXd weights(node_count_);
    const std::vector<Eigen::Index> offsets = orbitOffsets();
    for (Eigen::Index j = 0; j < orbitCount(); ++j) {
        for (Eigen::Index i = offsets[static_cast<std::size_t>(j)];
             i < offsets[static_cast<std::size_t>(j) + 1]; ++i) {
            weights[i] = unit.orbit_weights[j];
        }
    }
    return weights;
}

}  // namespace gpr::bo
