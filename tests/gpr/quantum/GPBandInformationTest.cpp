// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GPLineIntegralNEB.h"
#include "gpr/quantum/GaussianFunctionalDesign.h"

namespace bandinformationtest {
using namespace gpr::quantum;
using namespace gpr::quantum::functionaldesign;
void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}
gpr::AtomsConfiguration configuration()
{
    gpr::AtomsConfiguration result;
    result.atoms_mov.type.resize(1, 2);
    result.atoms_mov.type.setZero();
    result.atoms_froz_active.positions.resize(1, 0);
    result.atoms_froz_active.type.resize(1, 0);
    result.pairtype.resize(1, 1);
    result.pairtype.setZero();
    result.n_pt = 1;
    for (auto &entry: result.cell)
        entry = 0;
    return result;
}
Vector geometry(double bond)
{
    Vector result = Vector::Zero(6);
    result[0] = .2 - .5 * bond;
    result[1] = .1;
    result[2] = -.2;
    result[3] = .2 + .5 * bond;
    result[4] = .1;
    result[5] = -.2;
    return result;
}
gpr::InputParameters parameters()
{
    gpr::InputParameters result;
    result.sigma2.value = 1e-8;
    result.jitter_sigma2.value = 1e-8;
    result.magnSigma2.value = 1;
    result.max_iter.value = 3;
    result.report_level.value = 0;
    result.optimization_alg.value = "SCG_opt";
    return result;
}
void train(LineIntegralGPModel &model, const MassMetric &metric)
{
    std::vector<Vector> points;
    std::vector<PotentialEvaluation> values;
    for (int j = 0; j < 6; ++j) {
        const Vector x = geometry(.9 + .1 * j);
        const Eigen::Vector3d delta = x.tail(3) - x.head(3);
        const double radius = delta.norm();
        const double y = radius - 1.15;
        const double energy =
            .4 * y * y + .025 * y * y * y + .07 * y * y * y * y;
        const double slope = .8 * y + .075 * y * y + .28 * y * y * y;
        Vector gradient(6);
        gradient.head(3) = -slope * delta / radius;
        gradient.tail(3) = slope * delta / radius;
        points.push_back(metric.weighted(x));
        PotentialEvaluation measured;
        measured.energy = energy;
        measured.gradient = metric.gradient(gradient);
        values.push_back(measured);
    }
    model.refit(points, values);
    require(model.observations() == 6 && model.fittedObservations() == 6,
            "GP observations were not fitted");
}
std::vector<Vector> querySites(const MassMetric &metric)
{
    std::vector<Vector> result;
    result.push_back(metric.weighted(geometry(1.075)));
    result.push_back(metric.weighted(geometry(1.225)));
    result.push_back(metric.weighted(geometry(1.325)));
    return result;
}
std::vector<Measurement> observations(const Vector &scales)
{
    const Eigen::Index count = 3;
    std::vector<Measurement> result(count);
    for (Eigen::Index j = 0; j < count; ++j) {
        result[j].noise = Matrix::Zero(7, 7);
        for (Eigen::Index k = 0; k < 7; ++k) {
            const Eigen::Index channel = count * k + j;
            result[j].channels.push_back(channel);
            result[j].noise(k, k) = 1e-5 * scales[channel] * scales[channel];
        }
    }
    return result;
}
void compare(LineIntegralGPModel &first, LineIntegralGPModel &second,
             const MassMetric &a, const MassMetric &b)
{
    const auto sitesA = querySites(a);
    const auto sitesB = querySites(b);
    const Matrix covarianceA = first.posteriorObservationCovariance(sitesA);
    const Matrix covarianceB = second.posteriorObservationCovariance(sitesB);
    require(covarianceA.rows() == 21 && covarianceA.cols() == 21,
            "Joint GP channel dimensions differ");
    Vector scales = Vector::Ones(21);
    for (Eigen::Index k = 0; k < 6; ++k)
        scales.segment(3 * (k + 1), 3).setConstant(1 / b.roots()[k]);
    const Matrix expected =
        scales.asDiagonal() * covarianceA * scales.asDiagonal();
    const double massError = (covarianceB - expected).cwiseAbs().maxCoeff();
    require(massError < 1e-11 * std::max(1., expected.cwiseAbs().maxCoeff()),
            "Joint posterior covariance uses the wrong mass metric");
    Vector target = Vector::Zero(21);
    target[0] = 1;
    target[1] = -.25;
    target[2] = .5;
    const double functional =
        first.posteriorEnergyFunctionalVariance(sitesA, target.head(3));
    const double direct = target.dot(covarianceA * target);
    require(std::abs(functional - direct) <
                1e-8 * std::max(1., std::abs(functional)),
            "Joint covariance disagrees with band functional variance");
    const auto scoresA =
        scoreMeasurements(covarianceA, target, observations(Vector::Ones(21)));
    const auto scoresB =
        scoreMeasurements(covarianceB, target, observations(scales));
    double informationError = 0;
    for (std::size_t j = 0; j < scoresA.size(); ++j) {
        informationError = std::max(
            informationError,
            std::abs(scoresA[j].informationGain - scoresB[j].informationGain));
        require(std::abs(scoresA[j].varianceReduction -
                         scoresB[j].varianceReduction) < 1e-10,
                "Native force information depends on mass-coordinate units");
    }
    require(informationError < 1e-8,
            "Gaussian information depends on mass-coordinate units");
    std::cout.precision(17);
    std::cout << "mass_congruence_error=" << massError
              << "\ninformation_invariance_error=" << informationError
              << "\nfunctional_variance=" << functional << '\n';
}
void run()
{
    const Vector unitMass = Vector::Ones(6);
    Vector changedMass(6);
    changedMass.head(3).setConstant(4);
    changedMass.tail(3).setConstant(16);
    const MassMetric a(unitMass, geometry(1.1));
    const MassMetric b(changedMass, geometry(1.1));
    LineIntegralGPModel first(parameters(), configuration(), a);
    LineIntegralGPModel second(parameters(), configuration(), b);
    require(first.posteriorObservationCovariance({}).rows() == 0,
            "Empty covariance query is not empty");
    bool refused = false;
    try {
        (void)first.posteriorObservationCovariance(querySites(a));
    } catch (const std::logic_error &) {
        refused = true;
    }
    require(refused, "Unfitted joint posterior query was accepted");
    train(first, a);
    train(second, b);
    compare(first, second, a, b);
}
}  // namespace bandinformationtest
int main()
{
    try {
        bandinformationtest::run();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
