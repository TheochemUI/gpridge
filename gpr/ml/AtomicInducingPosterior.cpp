// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "AtomicInducingPosterior.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <set>
#include <stdexcept>
#include <utility>

#include "../linalg/CanonicalTileKernels.h"
#include "../linalg/CompensatedSum.h"
#include "../linalg/KernelInverse.h"
#include "../linalg/MpiCollectives.h"
#include "../linalg/SafeMath.h"
#include "../linalg/SerialEigenThreads.h"
#include "JointObservation.h"

namespace gpr {
namespace {
using Matrix = EigenMatrix;
using Vector = Eigen::VectorXd;

using PriorSum = linalg::CompensatedSum;

// Eigen's GEMM and LLT follow Eigen::nbThreads. A team larger than one
// splits the product (Eigen's parallelize_gemm) and the sum is not the
// serial sum. prior_trace - gram.trace() then falls below the tolerance in
// nonnegativeVariance. The same team does not finish inside the suite
// timeout when the machine is already saturated: the product waits on a
// peer the runtime never scheduled. Products here stay on one thread,
// which is the library product policy.
//
// The guard serializes every holder on one process-wide mutex. It must only
// cover local arithmetic: a collective (MPI_Allreduce, the exact-sum
// broadcast) entered under it would block while holding the mutex, and two
// fits on different communicators, or two threads of one rank that reach
// their collectives in a different order, would then wait on each other
// through the mutex and the network. fit, evaluate and the statistics
// reduction therefore take the guard around their local sections only.
using SerialEigenProducts = linalg::ScopedSerialEigenThreads;

// Keep the rounded product and its FMA residual separate until the complete
// covariance channel is accumulated; signed Jacobian pairs can cancel exactly.
void addTripleProduct(PriorSum& total, double scale, double left, double right)
{
    const double product = left * right;
    total.addProduct(scale, product);
    total.addProduct(scale, std::fma(left, right, -product));
}

void addScaled(PriorSum& total, double scale, const PriorSum& value)
{
    total.addProduct(scale, value.sum);
    total.addProduct(scale, value.corr);
}

void addScaledProduct(PriorSum& total, double scale, const PriorSum& left,
                      const PriorSum& right)
{
    addTripleProduct(total, scale, left.sum, right.sum);
    addTripleProduct(total, scale, left.sum, right.corr);
    addTripleProduct(total, scale, left.corr, right.sum);
    addTripleProduct(total, scale, left.corr, right.corr);
}

template <class Left, class Right>
PriorSum compensatedDot(const Eigen::MatrixBase<Left>& left,
                        const Eigen::MatrixBase<Right>& right)
{
    PriorSum result;
    for (Eigen::Index feature = 0; feature < left.size(); ++feature)
        result.addProduct(left.derived().coeff(feature),
                          right.derived().coeff(feature));
    return result;
}

PriorSum compensatedProjection(const std::vector<PriorSum>& values,
                               const Vector& delta)
{
    PriorSum result;
    for (Eigen::Index feature = 0; feature < delta.size(); ++feature)
        addScaled(result, delta(feature), values[feature]);
    return result;
}

void shareFailure(const linalg::MpiContext& context,
                  const std::exception_ptr& failure)
{
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    if (context.is_distributed()) {
        int failed = failure ? 1 : 0;
        if (MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX,
                          context.comm) != MPI_SUCCESS)
            throw std::runtime_error("could not share atomic fit status");
        if (failed && !failure)
            throw std::runtime_error("atomic fit failed on another rank");
    }
#endif
    if (failure) std::rethrow_exception(failure);
}

double nonnegativeVariance(double value, double prior)
{
    const double tolerance = 256.0 * std::numeric_limits<double>::epsilon() *
                             std::max(1.0, std::abs(prior));
    if (!std::isfinite(value) || value < -tolerance)
        throw std::runtime_error("atomic posterior variance is invalid");
    return std::max(0.0, value);
}

// Cholesky factor and solves routed through portable_tiles so compact
// arithmetic does not depend on Eigen's process-global thread count and
// never mutates it.
class SerialCholesky final : public linalg::KernelInverse {
public:
    [[nodiscard]] bool factorise(const Matrix& K)
    {
        if (K.rows() != K.cols()) {
            factored_ = false;
            return false;
        }
        lower_ = K;
        if (!linalg::portable_tiles::factorLowerGeneral(
                lower_.data(), lower_.outerStride(), lower_.rows())) {
            factored_ = false;
            return false;
        }
        factored_ = true;
        return true;
    }

    [[nodiscard]] Kind kind() const noexcept override
    {
        return Kind::RankLocal;
    }

    [[nodiscard]] Vector solve(const Vector& rhs) const override
    {
        if (!factored_) {
            throw std::logic_error(
                "SerialCholesky: solve called before factorise");
        }
        Vector result = rhs;
        linalg::portable_tiles::solveLeftGeneral(
            lower_.data(), lower_.outerStride(), true, result.data(),
            result.rows(), lower_.rows(), 1);
        linalg::portable_tiles::solveLeftGeneral(
            lower_.data(), lower_.outerStride(), false, result.data(),
            result.rows(), lower_.rows(), 1);
        return result;
    }

    [[nodiscard]] Matrix solve_mat(const Matrix& rhs) const override
    {
        if (!factored_) {
            throw std::logic_error(
                "SerialCholesky: solve_mat called before factorise");
        }
        Matrix result = rhs;
        linalg::portable_tiles::solveLeftGeneral(
            lower_.data(), lower_.outerStride(), true, result.data(),
            result.outerStride(), lower_.rows(), result.cols());
        linalg::portable_tiles::solveLeftGeneral(
            lower_.data(), lower_.outerStride(), false, result.data(),
            result.outerStride(), lower_.rows(), result.cols());
        return result;
    }

    [[nodiscard]] double log_det() const override
    {
        if (!factored_) {
            throw std::logic_error(
                "SerialCholesky: log_det called before factorise");
        }
        return 2.0 * lower_.diagonal().array().log().sum();
    }

    [[nodiscard]] double trace_inv_times(const Matrix& A) const override
    {
        return solve_mat(A).trace();
    }

private:
    Matrix lower_;
    bool factored_{false};
};
}  // namespace

struct AtomicInducingPosterior::Impl {
    struct Parameters {
        double magnitude = 0.0, energy_noise = 0.0, gradient_noise = 0.0;
        SpeciesEnvironmentKernel::LengthScales lengths;
        std::map<int, Eigen::Index> species_index;
    };
    struct Environment {
        std::vector<int> atomic_numbers;
        Matrix values;
        std::vector<Matrix> jacobians;
        // Jacobian rows map to Cartesian coordinates through support.
        std::vector<std::vector<Eigen::Index>> support;
    };
    struct PriorTracePair {
        double squared_distance;
        PriorSum direct, projection_product;
        int element;
        bool diagonal;
    };
    struct TrainingEnvironment {
        Eigen::Index index;
        Environment environment;
        std::vector<PriorTracePair> prior_trace;
    };
    struct Statistics {
        Matrix gram;
        Vector rhs;
        std::vector<Matrix> dgram;
        std::vector<Vector> drhs;
        Vector target_norm, prior_trace;

        template <class Visitor>
        void visit(Visitor&& visitor)
        {
            const auto entries = [&](auto& values) {
                for (Eigen::Index index = 0; index < values.size(); ++index)
                    visitor(values.data()[index]);
            };
            const auto triangle = [&](Matrix& matrix) {
                for (Eigen::Index column = 0; column < matrix.cols(); ++column)
                    for (Eigen::Index row = column; row < matrix.rows(); ++row)
                        visitor(matrix(row, column));
            };
            triangle(gram);
            entries(rhs);
            entries(target_norm);
            entries(prior_trace);
            for (auto& values: dgram)
                triangle(values);
            for (auto& values: drhs)
                entries(values);
        }
    };
    struct Whitening {
        Matrix lower;
        std::vector<Matrix> derivative;
    };
    struct Evaluation {
        Objective objective;
        Parameters parameters;
        Matrix inducing_lower;
        std::unique_ptr<SerialCholesky> posterior;
        Vector coefficients;
    };
    struct PendingEvaluation {
        Vector theta;
        Evaluation evaluation;
    };

    std::shared_ptr<const linalg::MpiCommunicator> communication;
    Observation observations;
    SpeciesEnvironmentKernel::Descriptor descriptor, values_descriptor;
    SpeciesEnvironmentKernel::SupportedDescriptor supported_descriptor;
    Basis basis;
    std::vector<int> species;
    std::vector<TrainingEnvironment> local_environments;
    double relative_jitter = 0.0, energy_reference = 0.0;
    bool prepared = false, fitted = false;
    Parameters fitted_parameters;
    Matrix inducing_lower;
    std::unique_ptr<linalg::KernelInverse> posterior_factor;
    Vector coefficients;
    std::mutex pending_mutex;
    std::unique_ptr<PendingEvaluation> pending_evaluation;

    void clearPending()
    {
        std::unique_ptr<PendingEvaluation> discarded;
        {
            const std::lock_guard lock(pending_mutex);
            discarded.swap(pending_evaluation);
        }
    }
    void retainEvaluation(const Vector& theta, Evaluation evaluation)
    {
        auto pending = std::make_unique<PendingEvaluation>(
            PendingEvaluation{theta, std::move(evaluation)});
        {
            const std::lock_guard lock(pending_mutex);
            pending.swap(pending_evaluation);
        }
    }
    std::unique_ptr<PendingEvaluation> takePending(const Vector& theta)
    {
        std::unique_ptr<PendingEvaluation> pending;
        {
            const std::lock_guard lock(pending_mutex);
            pending.swap(pending_evaluation);
        }
        if (pending && (pending->theta.size() != theta.size() ||
                        !(pending->theta.array() == theta.array()).all()))
            pending.reset();
        return pending;
    }

    linalg::MpiContext context() const
    {
        return communication ? communication->view()
                             : linalg::MpiContext::local();
    }
    Eigen::Index dimensions() const
    {
        return observations.R.cols();
    }
    Eigen::Index parameters() const
    {
        return 3 + species.size();
    }
    void clearFit() noexcept
    {
        fitted = false;
        inducing_lower.resize(0, 0);
        posterior_factor.reset();
        coefficients.resize(0);
    }
    void requireFit() const
    {
        if (!fitted) throw std::logic_error("atomic posterior is not fitted");
    }
    template <class Environments>
    void validateValues(const Environments& environment) const
    {
        const Eigen::Index atoms = environment.values.rows();
        if (atoms <= 0 || environment.values.cols() != basis.values.cols() ||
            !environment.values.allFinite() ||
            environment.atomic_numbers.size() !=
                static_cast<std::size_t>(atoms))
            throw std::invalid_argument("invalid atomic descriptor layout");
        for (const int element: environment.atomic_numbers)
            if (!std::binary_search(species.begin(), species.end(), element))
                throw std::invalid_argument(
                    "invalid atomic descriptor species");
    }
    void validateEnvironment(const AtomicEnvironments& environment) const
    {
        validateValues(environment);
        const Eigen::Index atoms = environment.values.rows();
        if (environment.jacobians.size() != static_cast<std::size_t>(atoms))
            throw std::invalid_argument("invalid atomic descriptor layout");
        for (Eigen::Index atom = 0; atom < atoms; ++atom) {
            const auto& jacobian = environment.jacobians[atom];
            if (jacobian.rows() != dimensions() ||
                jacobian.cols() != basis.values.cols() || !jacobian.allFinite())
                throw std::invalid_argument(
                    "invalid atomic descriptor Jacobian");
        }
    }
    Environment cacheEnvironment(AtomicEnvironments environment) const
    {
        validateEnvironment(environment);
        Environment result{std::move(environment.atomic_numbers),
                           std::move(environment.values),
                           {},
                           {}};
        result.support.resize(environment.jacobians.size());
        result.jacobians.reserve(environment.jacobians.size());
        for (std::size_t atom = 0; atom < environment.jacobians.size();
             ++atom) {
            const auto& jacobian = environment.jacobians[atom];
            auto& support = result.support[atom];
            for (Eigen::Index row = 0; row < jacobian.rows(); ++row)
                if ((jacobian.row(row).array() != 0.0).any())
                    support.push_back(row);
            Matrix compact(support.size(), jacobian.cols());
            for (std::size_t row = 0; row < support.size(); ++row)
                compact.row(row) = jacobian.row(support[row]);
            result.jacobians.push_back(std::move(compact));
        }
        return result;
    }

    Environment cacheEnvironment(SupportedAtomicEnvironments environment) const
    {
        validateValues(environment);
        const auto atoms = static_cast<std::size_t>(environment.values.rows());
        if (environment.dimensions != dimensions() ||
            environment.jacobians.size() != atoms ||
            environment.support.size() != atoms)
            throw std::invalid_argument(
                "invalid supported atomic descriptor layout");
        for (std::size_t atom = 0; atom < atoms; ++atom) {
            auto& jacobian = environment.jacobians[atom];
            auto& support = environment.support[atom];
            if (jacobian.rows() != static_cast<Eigen::Index>(support.size()) ||
                jacobian.cols() != basis.values.cols() || !jacobian.allFinite())
                throw std::invalid_argument(
                    "invalid supported atomic Jacobian");
            Eigen::Index previous = -1;
            std::vector<Eigen::Index> retained;
            for (std::size_t row = 0; row < support.size(); ++row) {
                if (support[row] <= previous || support[row] >= dimensions())
                    throw std::invalid_argument(
                        "invalid atomic Cartesian row support");
                previous = support[row];
                if ((jacobian.row(row).array() != 0.0).any())
                    retained.push_back(row);
            }
            if (retained.size() != support.size()) {
                Matrix compact(retained.size(), jacobian.cols());
                std::vector<Eigen::Index> indices;
                indices.reserve(retained.size());
                for (std::size_t row = 0; row < retained.size(); ++row) {
                    compact.row(row) = jacobian.row(retained[row]);
                    indices.push_back(support[retained[row]]);
                }
                jacobian = std::move(compact);
                support = std::move(indices);
            }
        }
        return {std::move(environment.atomic_numbers),
                std::move(environment.values), std::move(environment.jacobians),
                std::move(environment.support)};
    }

    Environment descriptorRows(const Vector& position) const
    {
        if (supported_descriptor)
            return cacheEnvironment(supported_descriptor(position));
        return cacheEnvironment(descriptor(position));
    }

    std::vector<PriorTracePair> cachePriorTrace(
        const Environment& environment) const
    {
        std::vector<PriorTracePair> result;
        std::map<int, std::size_t> counts;
        for (const int element: environment.atomic_numbers)
            ++counts[element];
        std::size_t pairs = 0;
        for (const auto& [element, count]: counts)
            pairs += count * (count + 1) / 2;
        result.reserve(pairs);
        for (Eigen::Index a = 0; a < environment.values.rows(); ++a)
            for (Eigen::Index b = 0; b <= a; ++b) {
                const int element = environment.atomic_numbers[a];
                if (element != environment.atomic_numbers[b]) continue;
                const Vector delta =
                    (environment.values.row(a) - environment.values.row(b))
                        .transpose();
                PriorTracePair pair{
                    delta.squaredNorm(), {}, {}, element, a == b};
                const auto& left = environment.support[a];
                const auto& right = environment.support[b];
                std::size_t ia = 0, ib = 0;
                while (ia < left.size() && ib < right.size()) {
                    if (left[ia] < right[ib]) {
                        ++ia;
                        continue;
                    }
                    if (right[ib] < left[ia]) {
                        ++ib;
                        continue;
                    }
                    const auto ja = environment.jacobians[a].row(ia);
                    const auto jb = environment.jacobians[b].row(ib);
                    addScaled(pair.direct, 1.0, compensatedDot(ja, jb));
                    addScaledProduct(pair.projection_product, 1.0,
                                     compensatedDot(ja, delta),
                                     compensatedDot(jb, delta));
                    ++ia;
                    ++ib;
                }
                result.push_back(pair);
            }
        return result;
    }

    Vector priorTrace(const std::vector<PriorTracePair>& pairs,
                      const Parameters& params) const
    {
        // Uniform energy and gradient noises weight separate prior traces.
        // Each pair retains both components of its compensated geometry sums.
        std::vector<PriorSum> energy(2 + species.size()),
            gradient(2 + species.size());
        for (const auto& pair: pairs) {
            const double length = params.lengths.at(pair.element);
            const double inverse = 1.0 / (length * length);
            const double distance = inverse * pair.squared_distance;
            const double value = (pair.diagonal ? 1.0 : 2.0) *
                                 params.magnitude * std::exp(-0.5 * distance);
            const double direct_weight = value * inverse;
            const double product_weight = -direct_weight * inverse;
            energy[0].add(value);
            addScaled(gradient[0], direct_weight, pair.direct);
            addScaled(gradient[0], product_weight, pair.projection_product);
            const auto derivative = 1 + params.species_index.at(pair.element);
            energy[derivative].addProduct(value, distance);
            addScaled(gradient[derivative], direct_weight * (distance - 2.0),
                      pair.direct);
            addScaled(gradient[derivative], product_weight * (distance - 4.0),
                      pair.projection_product);
        }
        Vector result = Vector::Zero(parameters() + 1);
        for (std::size_t index = 0; index < energy.size(); ++index) {
            PriorSum weighted;
            addScaled(weighted, 1.0 / params.energy_noise, energy[index]);
            addScaled(weighted, 1.0 / params.gradient_noise, gradient[index]);
            result(index) = weighted.value();
        }
        result(1) = result(0);
        PriorSum energy_noise, gradient_noise;
        addScaled(energy_noise, -1.0 / params.energy_noise, energy[0]);
        addScaled(gradient_noise, -1.0 / params.gradient_noise, gradient[0]);
        result(parameters() - 1) = energy_noise.value();
        result(parameters()) = gradient_noise.value();
        return result;
    }

    Parameters parse(const Vector& theta) const
    {
        if (!prepared)
            throw std::logic_error("atomic observations are not prepared");
        if (theta.size() != parameters() || !theta.allFinite())
            throw std::invalid_argument("invalid atomic posterior parameters");
        Parameters result;
        result.magnitude = std::exp(theta(0));
        result.energy_noise = std::exp(theta(theta.size() - 2));
        result.gradient_noise = std::exp(theta(theta.size() - 1));
        if (!(result.magnitude > 0.0) || !std::isfinite(result.magnitude) ||
            !(result.energy_noise > 0.0) ||
            !std::isfinite(result.energy_noise) ||
            !std::isfinite(1.0 / result.energy_noise) ||
            !(result.gradient_noise > 0.0) ||
            !std::isfinite(result.gradient_noise) ||
            !std::isfinite(1.0 / result.gradient_noise))
            throw std::invalid_argument("invalid atomic covariance scale");
        for (Eigen::Index index = 0;
             index < static_cast<Eigen::Index>(species.size()); ++index) {
            const double length = std::exp(theta(index + 1));
            const double inverse = 1.0 / (length * length);
            if (!(length > 0.0) || !std::isfinite(length) || !(inverse > 0.0) ||
                !std::isfinite(inverse))
                throw std::invalid_argument("invalid atomic length scale");
            result.lengths.emplace(species[index], length);
            result.species_index.emplace(species[index], index + 1);
        }
        return result;
    }

    std::vector<Matrix> inducingKernel(const Parameters& params) const
    {
        const Eigen::Index m = basis.values.rows();
        std::vector<Matrix> matrices(1 + parameters(), Matrix::Zero(m, m));
        for (Eigen::Index a = 0; a < m; ++a)
            for (Eigen::Index b = 0; b <= a; ++b) {
                const int element = basis.atomic_numbers[a];
                if (element != basis.atomic_numbers[b]) continue;
                const double length = params.lengths.at(element);
                const double distance =
                    (basis.values.row(a) - basis.values.row(b)).squaredNorm() /
                    (length * length);
                const double value =
                    params.magnitude * std::exp(-0.5 * distance);
                matrices[0](a, b) = matrices[0](b, a) = value;
                matrices[1](a, b) = matrices[1](b, a) = value;
                const auto derivative = 1 + params.species_index.at(element);
                matrices[derivative](a, b) = matrices[derivative](b, a) =
                    value * distance;
            }
        matrices[0].diagonal().array() += params.magnitude * relative_jitter;
        matrices[1].diagonal().array() += params.magnitude * relative_jitter;
        return matrices;
    }

    static Matrix whitenRows(const Matrix& rows, const Matrix& lower)
    {
        Matrix transposed = rows.transpose();
        linalg::portable_tiles::solveLeftGeneral(
            lower.data(), lower.outerStride(), true, transposed.data(),
            transposed.outerStride(), lower.rows(), transposed.cols());
        return transposed.transpose();
    }

    Whitening whitening(const Parameters& params) const
    {
        const auto kernel = inducingKernel(params);
        Matrix factor = kernel[0];
        if (!linalg::portable_tiles::factorLowerGeneral(
                factor.data(), factor.outerStride(), factor.rows()))
            throw std::runtime_error(
                "atomic inducing covariance is not positive definite");
        Whitening result;
        result.lower = factor.triangularView<Eigen::Lower>();
        result.derivative.assign(
            1 + species.size(),
            Matrix::Zero(basis.values.rows(), basis.values.rows()));
        // A scales with magnitude, including its relative regularization.
        result.derivative[0].diagonal().setConstant(0.5);
        for (std::size_t parameter = 1; parameter < result.derivative.size();
             ++parameter) {
            Matrix left = kernel[parameter + 1];
            linalg::portable_tiles::solveLeftGeneral(
                result.lower.data(), result.lower.outerStride(), true,
                left.data(), left.outerStride(), result.lower.rows(),
                left.cols());
            const Matrix normalized = whitenRows(left, result.lower);
            result.derivative[parameter] =
                normalized.triangularView<Eigen::Lower>();
            result.derivative[parameter].diagonal() *= 0.5;
        }
        return result;
    }

    std::vector<Matrix> crossRows(const Environment& cached,
                                  const Parameters& params, bool derivatives,
                                  bool energy_only = false) const
    {
        const auto& environment = cached;
        const Eigen::Index m = basis.values.rows();
        const Eigen::Index d = energy_only ? 0 : dimensions();
        const Eigen::Index count = derivatives ? 2 + species.size() : 1;
        std::vector<Matrix> rows(count, Matrix::Zero(d + 1, m));
        for (Eigen::Index atom = 0; atom < environment.values.rows(); ++atom) {
            const int element = environment.atomic_numbers[atom];
            const double length = params.lengths.at(element);
            const double inverse = 1.0 / (length * length);
            for (Eigen::Index center = 0; center < m; ++center) {
                if (element != basis.atomic_numbers[center]) continue;
                const Vector delta =
                    (environment.values.row(atom) - basis.values.row(center))
                        .transpose();
                const double distance = inverse * delta.squaredNorm();
                const double value =
                    params.magnitude * std::exp(-0.5 * distance);
                rows[0](0, center) += value;
                const auto derivative = 1 + params.species_index.at(element);
                if (derivatives)
                    rows[derivative](0, center) += value * distance;
                if (energy_only) continue;
                for (std::size_t index = 0; index < cached.support[atom].size();
                     ++index) {
                    const Eigen::Index row = cached.support[atom][index];
                    const double gradient =
                        -value * inverse *
                        environment.jacobians[atom].row(index).dot(delta);
                    rows[0](row + 1, center) += gradient;
                    if (derivatives)
                        rows[derivative](row + 1, center) +=
                            (distance - 2.0) * gradient;
                }
            }
        }
        if (derivatives) rows[1] = rows[0];
        return rows;
    }

    /// Direct prior diagonals require only vectors of Cartesian components.
    std::vector<Vector> priorDiagonal(const Environment& cached,
                                      const Parameters& params,
                                      bool derivatives,
                                      bool energy_only = false) const
    {
        const auto& environment = cached;
        const Eigen::Index d = energy_only ? 0 : dimensions();
        std::vector<std::vector<PriorSum>> sums(
            derivatives ? 2 + species.size() : 1, std::vector<PriorSum>(d + 1));
        for (Eigen::Index a = 0; a < environment.values.rows(); ++a)
            for (Eigen::Index b = 0; b <= a; ++b) {
                const int element = environment.atomic_numbers[a];
                if (element != environment.atomic_numbers[b]) continue;
                const double length = params.lengths.at(element);
                const double inverse = 1.0 / (length * length);
                const Vector delta =
                    (environment.values.row(a) - environment.values.row(b))
                        .transpose();
                const double distance = inverse * delta.squaredNorm();
                const double value = (a == b ? 1.0 : 2.0) * params.magnitude *
                                     std::exp(-0.5 * distance);
                const double direct_weight = value * inverse;
                const double product_weight = -direct_weight * inverse;
                sums[0][0].add(value);
                const auto derivative = 1 + params.species_index.at(element);
                if (derivatives)
                    sums[derivative][0].addProduct(value, distance);
                if (energy_only) continue;
                const auto& left = cached.support[a];
                const auto& right = cached.support[b];
                std::size_t ia = 0, ib = 0;
                while (ia < left.size() && ib < right.size()) {
                    if (left[ia] < right[ib]) {
                        ++ia;
                        continue;
                    }
                    if (right[ib] < left[ia]) {
                        ++ib;
                        continue;
                    }
                    const Eigen::Index row = left[ia];
                    const auto ja = environment.jacobians[a].row(ia);
                    const auto jb = environment.jacobians[b].row(ib);
                    const PriorSum direct = compensatedDot(ja, jb);
                    const PriorSum dl = compensatedDot(ja, delta);
                    const PriorSum dr = compensatedDot(jb, delta);
                    addScaled(sums[0][row + 1], direct_weight, direct);
                    addScaledProduct(sums[0][row + 1], product_weight, dl, dr);
                    if (derivatives) {
                        addScaled(sums[derivative][row + 1],
                                  direct_weight * (distance - 2.0), direct);
                        addScaledProduct(sums[derivative][row + 1],
                                         product_weight * (distance - 4.0), dl,
                                         dr);
                    }
                    ++ia;
                    ++ib;
                }
            }
        std::vector<Vector> diagonal(sums.size(), Vector(d + 1));
        for (std::size_t channel = 0; channel < sums.size(); ++channel)
            for (Eigen::Index row = 0; row <= d; ++row)
                diagonal[channel](row) = sums[channel][row].value();
        if (derivatives) diagonal[1] = diagonal[0];
        return diagonal;
    }

    Matrix priorBlock(const Environment& left, const Environment& right,
                      const Parameters& params) const
    {
        const Eigen::Index channels = dimensions() + 1;
        if (channels <= 0 ||
            channels > std::numeric_limits<Eigen::Index>::max() / channels)
            throw std::length_error("atomic covariance block is too large");
        std::vector<PriorSum> sums(static_cast<std::size_t>(channels) *
                                   static_cast<std::size_t>(channels));
        const auto entry = [&](Eigen::Index row,
                               Eigen::Index column) -> PriorSum& {
            return sums[column * channels + row];
        };
        for (Eigen::Index a = 0; a < left.values.rows(); ++a)
            for (Eigen::Index b = 0; b < right.values.rows(); ++b) {
                const int element = left.atomic_numbers[a];
                if (element != right.atomic_numbers[b]) continue;
                const double length = params.lengths.at(element);
                const double inverse = 1.0 / (length * length);
                const Vector delta =
                    (left.values.row(a) - right.values.row(b)).transpose();
                const double value =
                    params.magnitude *
                    std::exp(-0.5 * inverse * delta.squaredNorm());
                const double direct_weight = value * inverse;
                const double product_weight = -direct_weight * inverse;
                const auto& ja = left.jacobians[a];
                const auto& jb = right.jacobians[b];
                std::vector<PriorSum> dl(ja.rows()), dr(jb.rows());
                for (Eigen::Index row = 0; row < ja.rows(); ++row)
                    dl[row] = compensatedDot(ja.row(row), delta);
                for (Eigen::Index row = 0; row < jb.rows(); ++row)
                    dr[row] = compensatedDot(jb.row(row), delta);
                entry(0, 0).add(value);
                for (std::size_t i = 0; i < left.support[a].size(); ++i) {
                    const Eigen::Index row = 1 + left.support[a][i];
                    addScaled(entry(row, 0), -direct_weight, dl[i]);
                    for (std::size_t j = 0; j < right.support[b].size(); ++j) {
                        auto& gradient = entry(row, 1 + right.support[b][j]);
                        addScaled(gradient, direct_weight,
                                  compensatedDot(ja.row(i), jb.row(j)));
                        addScaledProduct(gradient, product_weight, dl[i],
                                         dr[j]);
                    }
                }
                for (std::size_t j = 0; j < right.support[b].size(); ++j)
                    addScaled(entry(0, 1 + right.support[b][j]), direct_weight,
                              dr[j]);
            }
        Matrix block(channels, channels);
        for (Eigen::Index column = 0; column < channels; ++column)
            for (Eigen::Index row = 0; row < channels; ++row)
                block(row, column) = entry(row, column).value();
        return block;
    }

    Statistics statistics(const Parameters& params,
                          const Whitening& transform) const
    {
        Statistics result;
        std::vector<linalg::ExactSum> exact;
        std::exception_ptr failure;
        try {
            [[maybe_unused]] const SerialEigenProducts serial_products;
            const Eigen::Index m = basis.values.rows(), p = parameters(),
                               d = dimensions();
            result = Statistics{Matrix::Zero(m, m),
                                Vector::Zero(m),
                                std::vector<Matrix>(p, Matrix::Zero(m, m)),
                                std::vector<Vector>(p, Vector::Zero(m)),
                                Vector::Zero(p + 1),
                                Vector::Zero(p + 1)};
            std::size_t entry_count = 0;
            result.visit([&](double&) { ++entry_count; });
            if (entry_count >
                static_cast<std::size_t>(std::numeric_limits<long long>::max()))
                throw std::length_error("atomic fit statistics do not fit");
            exact = std::vector<linalg::ExactSum>(entry_count);
            Vector precision =
                Vector::Constant(d + 1, 1.0 / params.gradient_noise);
            precision(0) = 1.0 / params.energy_noise;
            for (const auto& [index, environment, prior_trace]:
                 local_environments) {
                Statistics contribution{
                    Matrix::Zero(m, m),
                    Vector::Zero(m),
                    std::vector<Matrix>(p, Matrix::Zero(m, m)),
                    std::vector<Vector>(p, Vector::Zero(m)),
                    Vector::Zero(p + 1),
                    Vector::Zero(p + 1)};
                auto cross = crossRows(environment, params, true);
                cross[0] = whitenRows(cross[0], transform.lower);
                for (std::size_t parameter = 0;
                     parameter < transform.derivative.size(); ++parameter) {
                    cross[parameter + 1] =
                        whitenRows(cross[parameter + 1], transform.lower);
                    linalg::portable_tiles::subtractProduct<true>(
                        cross[parameter + 1], cross[0],
                        transform.derivative[parameter]);
                }
                contribution.prior_trace = priorTrace(prior_trace, params);
                Vector target(d + 1);
                target(0) = observations.E.data()[index] - energy_reference;
                target.tail(d) = observations.G.row(index).transpose();
                const Vector weighted_target = precision.cwiseProduct(target);
                const Matrix weighted_cross = precision.asDiagonal() * cross[0];
                linalg::portable_tiles::addMatrixProduct(
                    contribution.gram.data(), contribution.gram.outerStride(),
                    cross[0].data(), cross[0].outerStride(),
                    weighted_cross.data(), weighted_cross.outerStride(), m, m,
                    d + 1, 1.0, true, false);
                contribution.rhs.noalias() +=
                    cross[0].transpose() * weighted_target;
                contribution.target_norm(0) += target.dot(weighted_target);
                for (Eigen::Index parameter = 0;
                     parameter < static_cast<Eigen::Index>(species.size()) + 1;
                     ++parameter) {
                    Matrix term = Matrix::Zero(m, m);
                    linalg::portable_tiles::addMatrixProduct(
                        term.data(), term.outerStride(),
                        cross[parameter + 1].data(),
                        cross[parameter + 1].outerStride(),
                        weighted_cross.data(), weighted_cross.outerStride(), m,
                        m, d + 1, 1.0, true, false);
                    contribution.dgram[parameter] += term + term.transpose();
                    contribution.drhs[parameter].noalias() +=
                        cross[parameter + 1].transpose() * weighted_target;
                }
                for (const bool gradient: {false, true}) {
                    const Eigen::Index parameter = p - (gradient ? 1 : 2);
                    const Eigen::Index offset = gradient ? 1 : 0;
                    const Eigen::Index count = gradient ? d : 1;
                    const auto block = cross[0].middleRows(offset, count);
                    const auto weighted_block =
                        weighted_cross.middleRows(offset, count);
                    linalg::portable_tiles::addMatrixProduct(
                        contribution.dgram[parameter].data(),
                        contribution.dgram[parameter].outerStride(),
                        block.data(), block.outerStride(),
                        weighted_block.data(), weighted_block.outerStride(), m,
                        m, count, -1.0, true, false);
                    contribution.drhs[parameter].noalias() -=
                        block.transpose() *
                        weighted_target.segment(offset, count);
                    contribution.target_norm(parameter + 1) -=
                        target.segment(offset, count)
                            .dot(weighted_target.segment(offset, count));
                }
                // Each addend has a fixed configuration-sized evaluation;
                // exact merging preserves it across every MPI partition.
                std::size_t entry = 0;
                contribution.visit([&](double value) {
                    if (!std::isfinite(value))
                        throw std::runtime_error(
                            "atomic fit statistics are not finite");
                    exact[entry++].add(value);
                });
            }
        } catch (...) {
            failure = std::current_exception();
        }
        shareFailure(context(), failure);
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
        {
            const auto shape_context = context();
            if (shape_context.is_distributed()) {
                long long counts[2] = {static_cast<long long>(exact.size()),
                                       -static_cast<long long>(exact.size())};
                if (MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_LONG_LONG,
                                  MPI_MIN, shape_context.comm) != MPI_SUCCESS)
                    throw std::runtime_error(
                        "could not share atomic fit statistics shape");
                if (counts[0] != -counts[1])
                    throw std::runtime_error(
                        "atomic fit statistics shape differs across ranks");
            }
        }
#endif
        constexpr std::size_t chunk = 4096;
        for (std::size_t offset = 0; offset < exact.size(); offset += chunk)
            linalg::exact_sum_bcast(
                exact.data() + offset,
                static_cast<int>(std::min(chunk, exact.size() - offset)),
                context());
        std::size_t entry = 0;
        result.visit([&](double& value) { value = exact[entry++].value(); });
        result.gram = result.gram.selfadjointView<Eigen::Lower>();
        for (auto& derivative: result.dgram)
            derivative = derivative.selfadjointView<Eigen::Lower>();
        return result;
    }

    Evaluation evaluate(const Vector& theta) const
    {
        Parameters params;
        Whitening transform;
        std::exception_ptr failure;
        try {
            [[maybe_unused]] const SerialEigenProducts serial_products;
            params = parse(theta);
            transform = whitening(params);
        } catch (...) {
            failure = std::current_exception();
        }
        shareFailure(context(), failure);
        const auto sums = statistics(params, transform);
        // Every collective of this evaluation is behind us; what follows is
        // local to the rank.
        [[maybe_unused]] const SerialEigenProducts serial_products;
        auto posterior = std::make_unique<SerialCholesky>();
        Matrix covariance = sums.gram;
        covariance.diagonal().array() += 1.0;
        if (!posterior->factorise(covariance))
            throw std::runtime_error(
                "atomic whitened covariance is not positive definite");
        const Vector beta = posterior->solve(sums.rhs);
        const double gap = nonnegativeVariance(
            sums.prior_trace(0) - sums.gram.trace(), sums.prior_trace(0));
        const double n = static_cast<double>(observations.R.rows());
        const double d = static_cast<double>(dimensions());
        const double log_noise = n * (std::log(params.energy_noise) +
                                      d * std::log(params.gradient_noise));
        Objective objective;
        objective.trace_penalty = 0.5 * gap;
        objective.value =
            0.5 * (sums.target_norm(0) - sums.rhs.dot(beta) +
                   posterior->log_det() + log_noise +
                   n * (d + 1.0) * std::log(2.0 * std::numbers::pi) + gap);
        objective.gradient.resize(parameters());
        for (Eigen::Index parameter = 0; parameter < parameters();
             ++parameter) {
            const Matrix& change = sums.dgram[parameter];
            const double log_noise_derivative =
                parameter == parameters() - 2   ? n
                : parameter == parameters() - 1 ? n * d
                                                : 0.0;
            objective.gradient(parameter) =
                0.5 *
                (sums.target_norm(parameter + 1) -
                 2.0 * sums.drhs[parameter].dot(beta) +
                 beta.dot(change * beta) + posterior->trace_inv_times(change) +
                 log_noise_derivative + sums.prior_trace(parameter + 1) -
                 change.trace());
        }
        if (!std::isfinite(objective.value) ||
            !objective.gradient.allFinite() || !beta.allFinite())
            throw std::runtime_error(
                "atomic variational objective is not finite");
        return {std::move(objective), std::move(params),
                std::move(transform.lower), std::move(posterior), beta};
    }

    Environment query(const Eigen::VectorXd& position) const
    {
        requireFit();
        if (position.size() != dimensions() || !position.allFinite())
            throw std::invalid_argument("invalid atomic posterior query");
        return descriptorRows(position);
    }
    Environment queryValues(const Eigen::VectorXd& position) const
    {
        requireFit();
        if (position.size() != dimensions() || !position.allFinite())
            throw std::invalid_argument("invalid atomic posterior query");
        if (!values_descriptor && supported_descriptor)
            return descriptorRows(position);
        auto environment =
            (values_descriptor ? values_descriptor : descriptor)(position);
        if (values_descriptor)
            validateValues(environment);
        else
            validateEnvironment(environment);
        return {std::move(environment.atomic_numbers),
                std::move(environment.values),
                {},
                {}};
    }
    void validateQueries(const EigenMatrix& positions) const
    {
        requireFit();
        if (positions.cols() != dimensions() || !positions.allFinite())
            throw std::invalid_argument(
                "invalid atomic posterior query layout");
    }
};

AtomicInducingPosterior::AtomicInducingPosterior(
    std::shared_ptr<const linalg::MpiCommunicator> communication)
    : impl_(std::make_unique<Impl>())
{
    impl_->communication = std::move(communication);
}
AtomicInducingPosterior::~AtomicInducingPosterior() = default;
AtomicInducingPosterior::AtomicInducingPosterior(
    AtomicInducingPosterior&&) noexcept = default;
AtomicInducingPosterior& AtomicInducingPosterior::operator=(
    AtomicInducingPosterior&&) noexcept = default;

void AtomicInducingPosterior::prepare(
    const Observation& observations,
    SpeciesEnvironmentKernel::Descriptor descriptor, Basis basis,
    double inducing_relative_jitter, std::optional<double> energy_reference,
    SpeciesEnvironmentKernel::Descriptor values_descriptor,
    SpeciesEnvironmentKernel::SupportedDescriptor supported_descriptor)
{
    invalidate();
    std::exception_ptr failure;
    try {
        detail::requireJointTrainingObservation(observations,
                                                "atomic inducing posterior");
        if ((!descriptor && !supported_descriptor) ||
            basis.values.rows() <= 0 || basis.values.cols() <= 0 ||
            basis.atomic_numbers.size() !=
                static_cast<std::size_t>(basis.values.rows()) ||
            !basis.values.allFinite() || !(inducing_relative_jitter >= 0.0) ||
            !std::isfinite(inducing_relative_jitter) ||
            (energy_reference && !std::isfinite(*energy_reference)))
            throw std::invalid_argument("invalid atomic inducing basis");
        std::set<int> species(basis.atomic_numbers.begin(),
                              basis.atomic_numbers.end());
        if (*species.begin() <= 0)
            throw std::invalid_argument("invalid atomic inducing species");
        impl_->observations = observations;
        impl_->descriptor = std::move(descriptor);
        impl_->values_descriptor = std::move(values_descriptor);
        impl_->supported_descriptor = std::move(supported_descriptor);
        impl_->basis = std::move(basis);
        impl_->species.assign(species.begin(), species.end());
        impl_->relative_jitter = inducing_relative_jitter;
        impl_->energy_reference =
            energy_reference.value_or(observations.E.data()[0]);
        const auto context = impl_->context();
        for (Eigen::Index row = context.rank; row < observations.R.rows();
             row += context.nprocs) {
            auto environment =
                impl_->descriptorRows(observations.R.row(row).transpose());
            auto prior_trace = impl_->cachePriorTrace(environment);
            impl_->local_environments.push_back(
                {row, std::move(environment), std::move(prior_trace)});
        }
    } catch (...) {
        failure = std::current_exception();
    }
    try {
        shareFailure(impl_->context(), failure);
    } catch (...) {
        invalidate();
        throw;
    }
    impl_->prepared = true;
}

const std::vector<int>& AtomicInducingPosterior::parameterSpecies()
    const noexcept
{
    return impl_->species;
}
Eigen::VectorXd AtomicInducingPosterior::initialParameters(
    double magnitude_variance,
    const SpeciesEnvironmentKernel::LengthScales& lengths,
    double energy_noise_variance, double gradient_noise_variance) const
{
    Vector theta(impl_->parameters());
    theta(0) = std::log(magnitude_variance);
    for (Eigen::Index index = 0;
         index < static_cast<Eigen::Index>(impl_->species.size()); ++index)
        theta(index + 1) = std::log(lengths.at(impl_->species[index]));
    theta(theta.size() - 2) = std::log(energy_noise_variance);
    theta(theta.size() - 1) = std::log(gradient_noise_variance);
    (void)impl_->parse(theta);
    return theta;
}
AtomicInducingPosterior::Objective AtomicInducingPosterior::evaluate(
    const Vector& theta) const
{
    impl_->clearPending();
    try {
        auto evaluation = impl_->evaluate(theta);
        Objective objective = evaluation.objective;
        impl_->retainEvaluation(theta, std::move(evaluation));
        return objective;
    } catch (const std::exception&) {
        impl_->clearPending();
        return {std::numeric_limits<double>::infinity(),
                Vector::Constant(impl_->parameters(),
                                 std::numeric_limits<double>::quiet_NaN()),
                std::numeric_limits<double>::infinity()};
    }
}
bool AtomicInducingPosterior::fit(const Vector& theta)
{
    impl_->clearFit();
    try {
        auto pending = impl_->takePending(theta);
        int reuse = pending ? 1 : 0;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
        const auto context = impl_->context();
        if (context.is_distributed() &&
            MPI_Allreduce(MPI_IN_PLACE, &reuse, 1, MPI_INT, MPI_MIN,
                          context.comm) != MPI_SUCCESS)
            throw std::runtime_error("could not share atomic fit reuse status");
#endif
        // Every rank follows the same collective sequence even when only some
        // ranks retain an evaluation at the requested parameters.
        if (!reuse) pending.reset();
        auto evaluation =
            reuse ? std::move(pending->evaluation) : impl_->evaluate(theta);
        impl_->fitted_parameters = std::move(evaluation.parameters);
        impl_->inducing_lower = std::move(evaluation.inducing_lower);
        impl_->posterior_factor = std::move(evaluation.posterior);
        impl_->coefficients = std::move(evaluation.coefficients);
        impl_->fitted = true;
        return true;
    } catch (const std::exception&) {
        impl_->clearPending();
        return false;
    }
}
bool AtomicInducingPosterior::built() const noexcept
{
    return impl_->fitted;
}
void AtomicInducingPosterior::invalidate() noexcept
{
    impl_->clearPending();
    impl_->clearFit();
    impl_->prepared = false;
    impl_->observations.clear();
    impl_->descriptor = {};
    impl_->values_descriptor = {};
    impl_->supported_descriptor = {};
    impl_->basis = {};
    impl_->species.clear();
    impl_->local_environments.clear();
}
Eigen::Index AtomicInducingPosterior::observationCount() const noexcept
{
    return impl_->observations.R.rows() * (impl_->dimensions() + 1);
}
Eigen::Index AtomicInducingPosterior::inducingCount() const noexcept
{
    return impl_->basis.values.rows();
}
std::size_t AtomicInducingPosterior::cachedJacobianElements() const noexcept
{
    std::size_t elements = 0;
    for (const auto& cached: impl_->local_environments)
        for (const auto& jacobian: cached.environment.jacobians)
            elements += static_cast<std::size_t>(jacobian.size());
    return elements;
}

double AtomicInducingPosterior::inverseCartesianLengthScale(
    const Eigen::VectorXd& position) const
{
    const auto environment = impl_->query(position);
    double inverse_length = 0.0;
    for (std::size_t atom = 0; atom < environment.support.size(); ++atom) {
        const auto& jacobian = environment.jacobians[atom];
        const double norm = safemath::blueNorm2(
            jacobian.data(), static_cast<std::size_t>(jacobian.size()));
        inverse_length = std::max(inverse_length,
                                  norm / impl_->fitted_parameters.lengths.at(
                                             environment.atomic_numbers[atom]));
    }
    if (!std::isfinite(inverse_length))
        throw std::runtime_error("atomic Cartesian length scale is not finite");
    return inverse_length;
}

void AtomicInducingPosterior::calculatePotential(Observation& image) const
{
    impl_->validateQueries(image.R);
    image.E.resize(1, image.R.rows());
    image.G.resize(image.R.rows(), image.R.cols());
    std::vector<Impl::Environment> environments;
    environments.reserve(static_cast<std::size_t>(image.R.rows()));
    for (Eigen::Index row = 0; row < image.R.rows(); ++row)
        environments.push_back(impl_->query(image.R.row(row).transpose()));

    [[maybe_unused]] const SerialEigenProducts serial_products;
    for (Eigen::Index row = 0; row < image.R.rows(); ++row) {
        const Matrix cross = Impl::whitenRows(
            impl_->crossRows(environments[row], impl_->fitted_parameters,
                             false)[0],
            impl_->inducing_lower);
        if (cross.cols() > std::numeric_limits<int>::max() ||
            cross.rows() > std::numeric_limits<int>::max())
            throw std::length_error("atomic prediction product is too large");
        const Matrix columns = cross.transpose();
        std::vector<linalg::StoredProduct> products(cross.rows());
        for (Eigen::Index channel = 0; channel < cross.rows(); ++channel)
            products[channel] = {columns.col(channel).data(),
                                 impl_->coefficients.data(),
                                 static_cast<int>(cross.cols())};
        Vector mean(cross.rows());
        linalg::evaluateStoredProducts(products.data(),
                                       static_cast<int>(products.size()),
                                       linalg::productMode(), mean.data());
        image.E(0, row) = impl_->energy_reference + mean(0);
        image.G.row(row) = mean.tail(impl_->dimensions()).transpose();
    }
}
void AtomicInducingPosterior::calculateVariance(Observation& image) const
{
    impl_->validateQueries(image.R);
    image.E.resize(1, image.R.rows());
    image.G.resize(image.R.rows(), image.R.cols());
    std::vector<Impl::Environment> environments;
    environments.reserve(static_cast<std::size_t>(image.R.rows()));
    for (Eigen::Index row = 0; row < image.R.rows(); ++row)
        environments.push_back(impl_->query(image.R.row(row).transpose()));

    [[maybe_unused]] const SerialEigenProducts serial_products;
    for (Eigen::Index row = 0; row < image.R.rows(); ++row) {
        const Matrix cross = Impl::whitenRows(
            impl_->crossRows(environments[row], impl_->fitted_parameters,
                             false)[0],
            impl_->inducing_lower);
        const Vector prior = impl_->priorDiagonal(
            environments[row], impl_->fitted_parameters, false)[0];
        const Matrix correction =
            impl_->posterior_factor->solve_mat(cross.transpose()) -
            cross.transpose();
        Vector variance =
            prior + cross.cwiseProduct(correction.transpose()).rowwise().sum();
        for (Eigen::Index channel = 0; channel < variance.size(); ++channel)
            variance(channel) =
                nonnegativeVariance(variance(channel), prior(channel));
        image.E(0, row) = variance(0);
        image.G.row(row) = variance.tail(impl_->dimensions()).transpose();
    }
}
void AtomicInducingPosterior::calculateEnergyVariance(
    const EigenMatrix& positions, Eigen::RowVectorXd& variance) const
{
    impl_->validateQueries(positions);
    variance.resize(positions.rows());
    std::vector<Impl::Environment> environments;
    environments.reserve(static_cast<std::size_t>(positions.rows()));
    for (Eigen::Index row = 0; row < positions.rows(); ++row)
        environments.push_back(
            impl_->queryValues(positions.row(row).transpose()));

    [[maybe_unused]] const SerialEigenProducts serial_products;
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        const Matrix cross = Impl::whitenRows(
            impl_->crossRows(environments[row], impl_->fitted_parameters, false,
                             true)[0],
            impl_->inducing_lower);
        const double prior = impl_->priorDiagonal(
            environments[row], impl_->fitted_parameters, false, true)[0](0);
        const Matrix correction =
            impl_->posterior_factor->solve_mat(cross.transpose()) -
            cross.transpose();
        const double value =
            prior + cross.cwiseProduct(correction.transpose()).sum();
        variance(row) = nonnegativeVariance(value, prior);
    }
}
void AtomicInducingPosterior::calculateCovariance(const EigenMatrix& positions,
                                                  EigenMatrix& covariance) const
{
    impl_->validateQueries(positions);
    const Eigen::Index n = positions.rows(), d = impl_->dimensions();
    if (n < 0 || d < 0 ||
        (n > 0 && (d + 1) > std::numeric_limits<Eigen::Index>::max() / n))
        throw std::length_error("atomic covariance layout is too large");
    std::vector<Impl::Environment> environments;
    environments.reserve(static_cast<std::size_t>(n));
    for (Eigen::Index row = 0; row < n; ++row)
        environments.push_back(impl_->query(positions.row(row).transpose()));

    [[maybe_unused]] const SerialEigenProducts serial_products;
    Matrix cross(n * (d + 1), impl_->basis.values.rows());
    for (Eigen::Index row = 0; row < n; ++row) {
        const Matrix block = Impl::whitenRows(
            impl_->crossRows(environments[row], impl_->fitted_parameters,
                             false)[0],
            impl_->inducing_lower);
        for (Eigen::Index channel = 0; channel <= d; ++channel)
            cross.row(channel * n + row) = block.row(channel);
    }
    covariance.resize(n * (d + 1), n * (d + 1));
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j <= i; ++j) {
            const Matrix block = impl_->priorBlock(
                environments[i], environments[j], impl_->fitted_parameters);
            for (Eigen::Index a = 0; a <= d; ++a)
                for (Eigen::Index b = 0; b <= d; ++b) {
                    covariance(a * n + i, b * n + j) = block(a, b);
                    covariance(b * n + j, a * n + i) = block(a, b);
                }
        }
    const Vector prior = covariance.diagonal();
    const Matrix delta = impl_->posterior_factor->solve_mat(cross.transpose()) -
                         cross.transpose();
    linalg::portable_tiles::addMatrixProduct(
        covariance.data(), covariance.outerStride(), cross.data(),
        cross.outerStride(), delta.data(), delta.outerStride(),
        covariance.rows(), covariance.cols(), cross.cols(), 1.0, false, false);
    covariance = 0.5 * (covariance + covariance.transpose()).eval();
    for (Eigen::Index index = 0; index < covariance.rows(); ++index)
        covariance(index, index) =
            nonnegativeVariance(covariance(index, index), prior(index));
}
double AtomicInducingPosterior::functionalVariance(const EigenMatrix& positions,
                                                   const Vector& weights) const
{
    impl_->validateQueries(positions);
    const Eigen::Index n = positions.rows(), d = impl_->dimensions();
    if (n < 0 || d < 0 ||
        (n > 0 && (d + 1) > std::numeric_limits<Eigen::Index>::max() / n))
        throw std::length_error("atomic functional layout is too large");
    if (weights.size() != n * (d + 1) || !weights.allFinite())
        throw std::invalid_argument("invalid atomic functional weights");
    std::vector<Impl::Environment> environments;
    environments.reserve(static_cast<std::size_t>(n));
    for (Eigen::Index row = 0; row < n; ++row)
        environments.push_back(impl_->query(positions.row(row).transpose()));

    [[maybe_unused]] const SerialEigenProducts serial_products;
    std::vector<std::vector<std::vector<PriorSum>>> projected;
    Vector inducing = Vector::Zero(impl_->basis.values.rows());
    for (Eigen::Index row = 0; row < n; ++row) {
        Vector local(d + 1);
        for (Eigen::Index channel = 0; channel <= d; ++channel)
            local(channel) = weights(channel * n + row);
        const Matrix cross = Impl::whitenRows(
            impl_->crossRows(environments[row], impl_->fitted_parameters,
                             false)[0],
            impl_->inducing_lower);
        inducing.noalias() += cross.transpose() * local;
        projected.emplace_back();
        const auto& environment = environments[row];
        for (std::size_t atom = 0; atom < environment.jacobians.size();
             ++atom) {
            const auto& support = environment.support[atom];
            const auto& jacobian = environment.jacobians[atom];
            std::vector<PriorSum> features(jacobian.cols());
            for (std::size_t index = 0; index < support.size(); ++index)
                for (Eigen::Index feature = 0; feature < jacobian.cols();
                     ++feature)
                    features[feature].addProduct(jacobian(index, feature),
                                                 local(1 + support[index]));
            projected.back().push_back(std::move(features));
        }
    }
    PriorSum prior;
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            for (Eigen::Index a = 0; a < environments[i].values.rows(); ++a)
                for (Eigen::Index b = 0; b < environments[j].values.rows();
                     ++b) {
                    const int element = environments[i].atomic_numbers[a];
                    if (element != environments[j].atomic_numbers[b]) continue;
                    const double length =
                        impl_->fitted_parameters.lengths.at(element);
                    const double inverse = 1.0 / (length * length);
                    const Vector delta = (environments[i].values.row(a) -
                                          environments[j].values.row(b))
                                             .transpose();
                    const double kernel =
                        impl_->fitted_parameters.magnitude *
                        std::exp(-0.5 * inverse * delta.squaredNorm());
                    const auto& pi = projected[i][a];
                    const auto& pj = projected[j][b];
                    const PriorSum left = compensatedProjection(pi, delta);
                    const PriorSum right = compensatedProjection(pj, delta);
                    const double direct_weight = kernel * inverse;
                    addTripleProduct(prior, kernel, weights(i), weights(j));
                    addScaledProduct(prior, direct_weight,
                                     PriorSum{weights(i), 0.0}, right);
                    addScaledProduct(prior, -direct_weight,
                                     PriorSum{weights(j), 0.0}, left);
                    for (std::size_t feature = 0; feature < pi.size();
                         ++feature)
                        addScaledProduct(prior, direct_weight, pi[feature],
                                         pj[feature]);
                    addScaledProduct(prior, -direct_weight * inverse, left,
                                     right);
                }
    const double prior_value = prior.value();
    const double value =
        prior_value +
        inducing.dot(impl_->posterior_factor->solve(inducing) - inducing);
    return nonnegativeVariance(value, prior_value);
}
}  // namespace gpr
