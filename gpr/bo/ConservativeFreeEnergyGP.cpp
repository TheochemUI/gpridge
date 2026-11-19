// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "gpr/bo/ConservativeFreeEnergyGP.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gpr::bo {

namespace {

std::pair<Eigen::VectorXd, Eigen::VectorXd> gaussLegendreUnit(int order)
{
    if (order <= 0) {
        throw std::invalid_argument("quadrature order must be positive");
    }
    Eigen::MatrixXd jacobi = Eigen::MatrixXd::Zero(order, order);
    for (int row = 1; row < order; ++row) {
        const double value =
            static_cast<double>(row) /
            std::sqrt(4.0 * static_cast<double>(row) * row - 1.0);
        jacobi(row - 1, row) = value;
        jacobi(row, row - 1) = value;
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(jacobi);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Gauss-Legendre node construction failed");
    }
    Eigen::VectorXd nodes = 0.5 * (solver.eigenvalues().array() + 1.0);
    Eigen::VectorXd weights =
        solver.eigenvectors().row(0).array().square().transpose();
    return {nodes, weights};
}

}  // namespace

ConservativeFreeEnergyGP::ConservativeFreeEnergyGP(KernelEmbedding embedding,
                                                   double force_sign, double kT,
                                                   DerivativeGPConfig config)
    : process_(std::move(embedding), DerivativeBasis::None, config),
      force_sign_(force_sign),
      kT_(kT)
{
    if (force_sign != 1.0 && force_sign != -1.0) {
        throw std::invalid_argument("force_sign must be +1 or -1");
    }
    if (!(kT >= 0.0) || !std::isfinite(kT)) {
        throw std::invalid_argument("kT must be finite and non-negative");
    }
}

void ConservativeFreeEnergyGP::setObservations(
    const std::vector<MeanForceObservation>& data)
{
    const int dimension = process_.embedding().dimension();
    std::vector<DerivativeObservation> slopes;
    for (const MeanForceObservation& datum: data) {
        if (!(datum.standard_error >= 0.0) ||
            !std::isfinite(datum.standard_error)) {
            throw std::invalid_argument(
                "standard_error must be finite and non-negative");
        }
        if (datum.tangent.size() > 0) {
            DerivativeObservation slope;
            slope.point = datum.position;
            slope.direction = datum.tangent;
            slope.value = force_sign_ * datum.mean_force;
            slope.noise_variance = datum.standard_error * datum.standard_error;
            slopes.push_back(std::move(slope));
        } else {
            if (datum.force.size() != dimension) {
                throw std::invalid_argument(
                    "full force vector has the wrong dimension");
            }
            for (int axis = 0; axis < dimension; ++axis) {
                DerivativeObservation slope;
                slope.point = datum.position;
                slope.direction = Eigen::VectorXd::Unit(dimension, axis);
                slope.value = force_sign_ * datum.force[axis];
                slope.noise_variance =
                    datum.standard_error * datum.standard_error;
                slopes.push_back(std::move(slope));
            }
        }
    }
    process_.setObservations(std::move(slopes));
}

LinearFunctional ConservativeFreeEnergyGP::differenceFunctional(
    const Eigen::Ref<const Eigen::VectorXd>& a,
    const Eigen::Ref<const Eigen::VectorXd>& b) const
{
    FunctionalTerm upper;
    upper.point = b;
    upper.coefficient = 1.0;
    FunctionalTerm lower;
    lower.point = a;
    lower.coefficient = -1.0;
    return {upper, lower};
}

FreeEnergyDifference ConservativeFreeEnergyGP::deltaF(
    const Eigen::Ref<const Eigen::VectorXd>& a,
    const Eigen::Ref<const Eigen::VectorXd>& b) const
{
    const FunctionalPosterior posterior =
        process_.infer(differenceFunctional(a, b));
    FreeEnergyDifference result;
    result.mean = posterior.mean;
    result.variance = posterior.variance;
    result.standard_deviation = std::sqrt(posterior.variance);
    result.weights = posterior.weights;
    return result;
}

FreeEnergyProfile ConservativeFreeEnergyGP::profile(
    const Eigen::MatrixXd& path) const
{
    const Eigen::Index count = path.rows();
    if (count < 2 || path.cols() != process_.embedding().dimension()) {
        throw std::invalid_argument(
            "path needs two or more points of the model "
            "dimension");
    }
    const Eigen::Index steps = count - 1;
    std::vector<LinearFunctional> functionals;
    std::vector<FunctionalVectors> vectors;
    for (Eigen::Index k = 1; k < count; ++k) {
        functionals.push_back(
            differenceFunctional(Eigen::VectorXd(path.row(0).transpose()),
                                 Eigen::VectorXd(path.row(k).transpose())));
        vectors.push_back(process_.vectors(functionals.back()));
    }
    FreeEnergyProfile result;
    result.mean = Eigen::VectorXd::Zero(count);
    result.covariance = Eigen::MatrixXd::Zero(count, count);
    for (Eigen::Index i = 0; i < steps; ++i) {
        const auto index = static_cast<std::size_t>(i);
        result.mean[i + 1] =
            process_
                .infer(vectors[index], process_.covariance(functionals[index],
                                                           functionals[index]))
                .mean;
        for (Eigen::Index j = 0; j <= i; ++j) {
            const auto other = static_cast<std::size_t>(j);
            const double value = process_.posteriorCovariance(
                vectors[index], vectors[other],
                process_.covariance(functionals[index], functionals[other]));
            result.covariance(i + 1, j + 1) = value;
            result.covariance(j + 1, i + 1) = value;
        }
    }
    return result;
}

FreeEnergyGradient ConservativeFreeEnergyGP::gradient(
    const Eigen::Ref<const Eigen::VectorXd>& x) const
{
    const int dimension = process_.embedding().dimension();
    std::vector<LinearFunctional> functionals;
    std::vector<FunctionalVectors> vectors;
    for (int axis = 0; axis < dimension; ++axis) {
        FunctionalTerm term;
        term.point = x;
        term.direction = Eigen::VectorXd::Unit(dimension, axis);
        functionals.push_back({term});
        vectors.push_back(process_.vectors(functionals.back()));
    }
    FreeEnergyGradient result;
    result.mean = Eigen::VectorXd(dimension);
    result.covariance = Eigen::MatrixXd(dimension, dimension);
    for (int i = 0; i < dimension; ++i) {
        const auto row = static_cast<std::size_t>(i);
        result.mean[i] =
            process_
                .infer(vectors[row],
                       process_.covariance(functionals[row], functionals[row]))
                .mean;
        for (int j = 0; j <= i; ++j) {
            const auto column = static_cast<std::size_t>(j);
            const double value = process_.posteriorCovariance(
                vectors[row], vectors[column],
                process_.covariance(functionals[row], functionals[column]));
            result.covariance(i, j) = value;
            result.covariance(j, i) = value;
        }
    }
    return result;
}

Eigen::VectorXd ConservativeFreeEnergyGP::force(
    const Eigen::Ref<const Eigen::VectorXd>& x) const
{
    return force_sign_ * gradient(x).mean;
}

double ConservativeFreeEnergyGP::lineIntegral(const Eigen::MatrixXd& path,
                                              int order) const
{
    if (path.rows() < 2 || path.cols() != process_.embedding().dimension()) {
        throw std::invalid_argument(
            "path needs two or more points of the model "
            "dimension");
    }
    const auto [nodes, weights] = gaussLegendreUnit(order);
    long double total = 0.0L;
    for (Eigen::Index k = 0; k + 1 < path.rows(); ++k) {
        const Eigen::VectorXd start = path.row(k).transpose();
        const Eigen::VectorXd step = path.row(k + 1).transpose() - start;
        for (int node = 0; node < order; ++node) {
            FunctionalTerm term;
            term.point = start + nodes[node] * step;
            term.direction = step;
            total += static_cast<long double>(weights[node]) *
                     process_
                         .infer(process_.vectors(LinearFunctional{term}),
                                process_.covariance({term}, {term}))
                         .mean;
        }
    }
    return static_cast<double>(total);
}

double ConservativeFreeEnergyGP::varianceReduction(
    const Eigen::Ref<const Eigen::VectorXd>& a,
    const Eigen::Ref<const Eigen::VectorXd>& b,
    const Eigen::Ref<const Eigen::VectorXd>& position,
    const Eigen::Ref<const Eigen::VectorXd>& tangent,
    double standard_error) const
{
    if (!(standard_error >= 0.0) || !std::isfinite(standard_error)) {
        throw std::invalid_argument("standard_error must be finite and >= 0");
    }
    const LinearFunctional difference = differenceFunctional(a, b);
    FunctionalTerm term;
    term.point = position;
    term.direction = tangent;
    const LinearFunctional candidate{term};
    const FunctionalVectors difference_vectors = process_.vectors(difference);
    const FunctionalVectors candidate_vectors = process_.vectors(candidate);
    const double candidate_prior = process_.covariance(candidate, candidate);
    const FunctionalPosterior candidate_posterior =
        process_.infer(candidate_vectors, candidate_prior);
    const double covariance = process_.posteriorCovariance(
        difference_vectors, candidate_vectors,
        process_.covariance(difference, candidate));
    const double predictive =
        candidate_posterior.variance + standard_error * standard_error;
    const double current =
        process_
            .infer(difference_vectors,
                   process_.covariance(difference, difference))
            .variance;
    if (!(predictive >
          128.0 * std::numeric_limits<double>::epsilon() * candidate_prior)) {
        return 0.0;
    }
    return std::min(current, covariance * covariance / predictive);
}

Eigen::MatrixXd ConservativeFreeEnergyGP::pathTangents(
    const Eigen::MatrixXd& path)
{
    const Eigen::Index count = path.rows();
    if (count < 2) {
        throw std::invalid_argument("path needs two or more points");
    }
    Eigen::MatrixXd tangents(count, path.cols());
    auto chord = [&](Eigen::Index k) {
        return (path.row(k + 1) - path.row(k)).norm();
    };
    for (Eigen::Index k = 0; k < count; ++k) {
        Eigen::RowVectorXd t;
        if (count == 2) {
            t = path.row(1) - path.row(0);
        } else if (k == 0) {
            const double h1 = chord(0);
            const double h2 = chord(1);
            t = -(2.0 * h1 + h2) / (h1 * (h1 + h2)) * path.row(0) +
                (h1 + h2) / (h1 * h2) * path.row(1) -
                h1 / (h2 * (h1 + h2)) * path.row(2);
        } else if (k == count - 1) {
            const double h1 = chord(count - 3);
            const double h2 = chord(count - 2);
            t = h2 / (h1 * (h1 + h2)) * path.row(count - 3) -
                (h1 + h2) / (h1 * h2) * path.row(count - 2) +
                (h1 + 2.0 * h2) / (h2 * (h1 + h2)) * path.row(count - 1);
        } else {
            const double h1 = chord(k - 1);
            const double h2 = chord(k);
            t = -h2 / (h1 * (h1 + h2)) * path.row(k - 1) +
                (h2 - h1) / (h1 * h2) * path.row(k) +
                h1 / (h2 * (h1 + h2)) * path.row(k + 1);
        }
        const double norm = t.norm();
        if (!(norm > 0.0)) {
            throw std::invalid_argument("path has a repeated point");
        }
        tangents.row(k) = t / norm;
    }
    return tangents;
}

}  // namespace gpr::bo
