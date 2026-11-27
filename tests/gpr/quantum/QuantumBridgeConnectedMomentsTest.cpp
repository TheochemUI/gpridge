// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <iostream>
#include <stdexcept>

#include "gpr/quantum/QuantumBridgeSecondCumulant.h"

namespace connectedmoments {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
struct Expansion {
    double energyFirst = 0;
    double energySecond = 0;
    Vector meanFirst = Vector::Zero(2);
    Vector meanSecond = Vector::Zero(2);
    Matrix covarianceFirst = Matrix::Zero(2, 2);
    Matrix covarianceSecond = Matrix::Zero(2, 2);
};
struct Model {
    double hbar = .9;
    Vector frequencies;
    std::vector<quantumbridge::PolynomialTerm> terms;
};
void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}
void addTerm(Model &model, double coefficient, unsigned first, unsigned second)
{
    quantumbridge::PolynomialTerm term;
    term.coefficient = coefficient;
    term.powers.push_back(first);
    term.powers.push_back(second);
    model.terms.push_back(term);
}
Model testModel()
{
    Model result;
    result.frequencies.resize(2);
    result.frequencies[0] = .8;
    result.frequencies[1] = 1.7;
    addTerm(result, .17, 2, 1);
    addTerm(result, -.11, 1, 2);
    addTerm(result, .09, 3, 0);
    addTerm(result, .07, 4, 0);
    addTerm(result, .05, 0, 4);
    addTerm(result, .08, 2, 2);
    return result;
}
Matrix tensor(const Matrix &a, const Matrix &b)
{
    Matrix result(a.rows() * b.rows(), a.cols() * b.cols());
    for (Eigen::Index i = 0; i < a.rows(); ++i)
        for (Eigen::Index j = 0; j < a.cols(); ++j)
            result.block(i * b.rows(), j * b.cols(), b.rows(), b.cols()) =
                a(i, j) * b;
    return result;
}
Matrix position(unsigned count, double scale)
{
    Matrix result = Matrix::Zero(count, count);
    for (unsigned i = 1; i < count; ++i) {
        result(i - 1, i) = scale * std::sqrt(double(i));
        result(i, i - 1) = result(i - 1, i);
    }
    return result;
}
Matrix power(const Matrix &value, unsigned exponent)
{
    Matrix result = Matrix::Identity(value.rows(), value.cols());
    for (unsigned i = 0; i < exponent; ++i)
        result = (result * value).eval();
    return result;
}
Expansion spectralExpansion(const Model &model)
{
    const unsigned count = 8;
    const Matrix identity = Matrix::Identity(count, count);
    std::vector<Matrix> coordinates;
    coordinates.push_back(tensor(
        position(count, std::sqrt(model.hbar / (2 * model.frequencies[0]))),
        identity));
    coordinates.push_back(tensor(
        identity,
        position(count, std::sqrt(model.hbar / (2 * model.frequencies[1])))));
    Matrix residual = Matrix::Zero(count * count, count * count);
    for (const auto &term: model.terms)
        residual += double(term.coefficient) *
                    power(coordinates[0], term.powers[0]) *
                    power(coordinates[1], term.powers[1]);
    Vector gap = Vector::Zero(count * count);
    for (unsigned i = 0; i < count; ++i)
        for (unsigned j = 0; j < count; ++j)
            gap[i * count + j] = model.hbar * (i * model.frequencies[0] +
                                               j * model.frequencies[1]);
    Vector first = Vector::Zero(count * count);
    for (Eigen::Index n = 1; n < first.size(); ++n)
        first[n] = -residual(n, 0) / gap[n];
    const Vector numerator = -residual * first + residual(0, 0) * first;
    Vector second = Vector::Zero(count * count);
    second[0] = -.5 * first.squaredNorm();
    for (Eigen::Index n = 1; n < second.size(); ++n)
        second[n] = numerator[n] / gap[n];
    Expansion result;
    result.energyFirst = residual(0, 0);
    result.energySecond = residual.row(0).dot(first);
    for (unsigned i = 0; i < 2; ++i) {
        result.meanFirst[i] = 2 * (coordinates[i] * first)[0];
        result.meanSecond[i] = first.dot(coordinates[i] * first) +
                               2 * (coordinates[i] * second)[0];
        for (unsigned j = 0; j < 2; ++j) {
            const Matrix observable = coordinates[i] * coordinates[j];
            result.covarianceFirst(i, j) = 2 * (observable * first)[0];
            result.covarianceSecond(i, j) =
                first.dot(observable * first) + 2 * (observable * second)[0];
        }
    }
    result.covarianceSecond -= result.meanFirst * result.meanFirst.transpose();
    return result;
}
struct GaussianSums {
    double normalizationFirst = 0;
    double normalizationSecond = 0;
    Vector meanFirst = Vector::Zero(2);
    Vector meanSecond = Vector::Zero(2);
    Matrix momentFirst = Matrix::Zero(2, 2);
    Matrix momentSecond = Matrix::Zero(2, 2);
};
struct DensityJet {
    double first = 0;
    double second = 0;
};
DensityJet densityCoefficients(const Model &model, double duration,
                               const Vector &endpoint)
{
    const Vector zero = Vector::Zero(2);
    const auto first = quantumbridge::integrateQuantumBridgeResidual(
        model.frequencies, model.hbar, duration, zero, endpoint, model.terms);
    const auto second = quantumbridge::integrateQuantumBridgeSecondCumulant(
        model.frequencies, model.hbar, duration, zero, endpoint, model.terms);
    require(first.integrationConverged && second.integrationConverged,
            "Connected endpoint quadrature did not resolve");
    const double scaled = double(first.excessFirstCumulant) / model.hbar;
    DensityJet result;
    result.first = -2 * scaled;
    result.second = 2 * scaled * scaled + double(second.excessSecondCumulant) /
                                              (model.hbar * model.hbar);
    return result;
}
GaussianSums endpointSums(const Model &model, double duration)
{
    const Matrix jacobi = position(8, std::sqrt(.5));
    const Eigen::SelfAdjointEigenSolver<Matrix> quadrature(jacobi);
    require(quadrature.info() == Eigen::Success, "Hermite eigenproblem failed");
    GaussianSums result;
    for (Eigen::Index i = 0; i < 8; ++i) {
        for (Eigen::Index j = 0; j < 8; ++j) {
            Vector point(2);
            point[0] = std::sqrt(model.hbar / model.frequencies[0]) *
                       quadrature.eigenvalues()[i];
            point[1] = std::sqrt(model.hbar / model.frequencies[1]) *
                       quadrature.eigenvalues()[j];
            const double weight = std::pow(quadrature.eigenvectors()(0, i) *
                                               quadrature.eigenvectors()(0, j),
                                           2);
            const auto jet = densityCoefficients(model, duration, point);
            const Matrix moment = point * point.transpose();
            result.normalizationFirst += weight * jet.first;
            result.normalizationSecond += weight * jet.second;
            result.meanFirst += weight * jet.first * point;
            result.meanSecond += weight * jet.second * point;
            result.momentFirst += weight * jet.first * moment;
            result.momentSecond += weight * jet.second * moment;
        }
    }
    return result;
}
Expansion bridgeExpansion(const Model &model)
{
    const double duration = 40 / model.frequencies.minCoeff();
    const Vector zero = Vector::Zero(2);
    const auto first = quantumbridge::integrateQuantumBridgeResidual(
        model.frequencies, model.hbar, duration, zero, zero, model.terms);
    const auto second = quantumbridge::integrateQuantumBridgeSecondCumulant(
        model.frequencies, model.hbar, duration, zero, zero, model.terms);
    require(first.integrationConverged && second.integrationConverged,
            "Connected bulk integral did not resolve");
    const auto sums = endpointSums(model, duration);
    Matrix reference = Matrix::Zero(2, 2);
    reference(0, 0) = model.hbar / (2 * model.frequencies[0]);
    reference(1, 1) = model.hbar / (2 * model.frequencies[1]);
    Expansion result;
    result.energyFirst = double(first.durationDerivative);
    result.energySecond = -double(second.durationDerivative) / (2 * model.hbar);
    result.meanFirst = sums.meanFirst;
    result.meanSecond =
        sums.meanSecond - sums.meanFirst * sums.normalizationFirst;
    result.covarianceFirst =
        sums.momentFirst - reference * sums.normalizationFirst;
    result.covarianceSecond =
        sums.momentSecond - sums.momentFirst * sums.normalizationFirst;
    result.covarianceSecond +=
        reference * (sums.normalizationFirst * sums.normalizationFirst -
                     sums.normalizationSecond);
    result.covarianceSecond -= sums.meanFirst * sums.meanFirst.transpose();
    return result;
}
void compare(const Expansion &actual, const Expansion &reference)
{
    const double energyError =
        std::max(std::abs(actual.energyFirst - reference.energyFirst),
                 std::abs(actual.energySecond - reference.energySecond));
    const double meanError =
        std::max((actual.meanFirst - reference.meanFirst).norm(),
                 (actual.meanSecond - reference.meanSecond).norm());
    const double covarianceError =
        std::max((actual.covarianceFirst - reference.covarianceFirst).norm(),
                 (actual.covarianceSecond - reference.covarianceSecond).norm());
    require(
        energyError < 1e-9,
        "Coupled bridge energy disagrees with spectral perturbation theory");
    require(meanError < 1e-8,
            "Coupled bridge mean disagrees with spectral perturbation theory");
    require(covarianceError < 1e-8,
            "Coupled physical covariance disagrees with spectral perturbation "
            "theory");
    require(reference.covarianceSecond(0, 1) != 0,
            "Mixed force terms must exercise cross covariance");
    require(
        (actual.covarianceSecond - actual.covarianceSecond.transpose()).norm() <
            1e-12,
        "Physical covariance is not symmetric");
    std::cout.precision(17);
    std::cout << "energy_error=" << energyError << "\nmean_error=" << meanError
              << "\ncovariance_error=" << covarianceError
              << "\nsecond_energy=" << actual.energySecond
              << "\nsecond_mean=" << actual.meanSecond.transpose()
              << "\nsecond_covariance=\n"
              << actual.covarianceSecond << "\nreference_second_covariance=\n"
              << reference.covarianceSecond << '\n';
}
}  // namespace connectedmoments
int main()
{
    try {
        const auto model = connectedmoments::testModel();
        const auto reference = connectedmoments::spectralExpansion(model);
        const auto actual = connectedmoments::bridgeExpansion(model);
        connectedmoments::compare(actual, reference);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
