// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "bench/quantum/DerivativeObservationKernel.h"

using gpr::quantum::DenseDerivativeGaussianProcess;
using gpr::quantum::DerivativeJetPrediction;
using gpr::quantum::DerivativeObservation;
using gpr::quantum::squaredExponentialDerivativeCovariance;

namespace {
void check(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

DerivativeObservation observation(Eigen::Vector2d point, unsigned char first,
                                  unsigned char second)
{
    return {point, {first, second}};
}
}  // namespace

int main()
{
    try {
        const Eigen::Vector2d lengths(0.7, 1.3);
        const double variance = 2.4;
        const auto x = observation(Eigen::Vector2d(0.2, -0.4), 1, 0);
        const auto y = observation(Eigen::Vector2d(-0.3, 0.8), 0, 2);
        const double forward =
            squaredExponentialDerivativeCovariance(x, y, lengths, variance);
        const double reverse =
            squaredExponentialDerivativeCovariance(y, x, lengths, variance);
        check(std::abs(forward - reverse) < 1e-13,
              "Mixed derivative covariance must be symmetric under observation "
              "exchange");

        const auto center =
            DerivativeObservation{Eigen::VectorXd::Zero(1), {0}};
        const auto gradient =
            DerivativeObservation{Eigen::VectorXd::Zero(1), {1}};
        const auto hessian =
            DerivativeObservation{Eigen::VectorXd::Zero(1), {2}};
        const Eigen::VectorXd length = Eigen::VectorXd::Constant(1, 2.0);
        check(std::abs(squaredExponentialDerivativeCovariance(center, center,
                                                              length, 3.0) -
                       3.0) < 1e-14,
              "Function variance at a coincident point must equal signal "
              "variance");
        check(std::abs(squaredExponentialDerivativeCovariance(
                           gradient, gradient, length, 3.0) -
                       0.75) < 1e-14,
              "Coincident gradient covariance must equal sigma squared over "
              "length squared");
        check(std::abs(squaredExponentialDerivativeCovariance(hessian, center,
                                                              length, 3.0) +
                       0.75) < 1e-14,
              "Coincident Hessian-to-function covariance must be negative "
              "inverse length squared");
        check(std::abs(squaredExponentialDerivativeCovariance(hessian, hessian,
                                                              length, 3.0) -
                       0.5625) < 1e-14,
              "Coincident Hessian covariance must equal three inverse length "
              "fourth powers");

        const auto f = observation(Eigen::Vector2d(0.1, 0.3), 0, 0);
        const auto h00 = observation(Eigen::Vector2d(0.1, 0.3), 2, 0);
        const auto h11 = observation(Eigen::Vector2d(0.1, 0.3), 0, 2);
        const auto h01 = observation(Eigen::Vector2d(0.1, 0.3), 1, 1);
        const auto samePointHessianCovariance =
            squaredExponentialDerivativeCovariance(h00, h11, lengths, variance);
        const auto mixedPointHessianCovariance =
            squaredExponentialDerivativeCovariance(h01, h01, lengths, variance);
        check(std::abs(samePointHessianCovariance -
                       variance / (lengths[0] * lengths[0] * lengths[1] *
                                   lengths[1])) < 1e-13,
              "Distinct Hessian axes at coincidence must use the mixed "
              "inverse-length product");
        check(std::abs(mixedPointHessianCovariance -
                       variance / (lengths[0] * lengths[0] * lengths[1] *
                                   lengths[1])) < 1e-13,
              "Mixed Hessian covariance at coincidence must use the mixed "
              "inverse-length product");

        const double step = 1e-4;
        auto plus = f;
        auto minus = f;
        plus.point[0] += step;
        minus.point[0] -= step;
        const auto fx = observation(Eigen::Vector2d(0.1, 0.3), 1, 0);
        const double finiteDifference = (squaredExponentialDerivativeCovariance(
                                             plus, f, lengths, variance) -
                                         squaredExponentialDerivativeCovariance(
                                             minus, f, lengths, variance)) /
                                        (2.0 * step);
        check(
            std::abs(finiteDifference - squaredExponentialDerivativeCovariance(
                                            fx, f, lengths, variance)) < 1e-8,
            "Derivative covariance must agree with independent finite "
            "differences");

        bool rejected = false;
        try {
            (void)squaredExponentialDerivativeCovariance(
                observation(Eigen::Vector2d::Zero(), 5, 0), f, lengths,
                variance);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected,
              "Derivative order above two must be rejected per coordinate");

        Eigen::VectorXd oneLength = Eigen::VectorXd::Constant(1, 1.0);
        DenseDerivativeGaussianProcess model(oneLength, 10.0);
        std::vector<DerivativeObservation> training;
        Eigen::VectorXd values(9);
        Eigen::VectorXd noise = Eigen::VectorXd::Constant(9, 1e-12);
        Eigen::Index row = 0;
        for (double q: {-1.0, 0.0, 1.0}) {
            const Eigen::VectorXd point = Eigen::VectorXd::Constant(1, q);
            training.push_back({point, {0}});
            values[row++] = q * q;
            training.push_back({point, {1}});
            values[row++] = 2.0 * q;
            training.push_back({point, {2}});
            values[row++] = 2.0;
        }
        model.fit(training, values, noise);
        check(model.observationCount() == training.size(),
              "Direct derivative GP must retain energy, gradient and Hessian "
              "observations");
        for (std::size_t index = 0; index < training.size(); ++index) {
            const auto prediction = model.predict(training[index]);
            check(std::abs(prediction.mean -
                           values[static_cast<Eigen::Index>(index)]) < 1e-6,
                  "Direct derivative GP must reproduce each conditioned "
                  "observation");
            check(prediction.variance < 1e-8,
                  "Direct derivative GP variance must contract at a "
                  "conditioned observation");
        }
        const DerivativeJetPrediction jet =
            model.predictJet(Eigen::VectorXd::Zero(1));
        check(std::abs(jet.energy) < 1e-6 && jet.gradient.size() == 1 &&
                  std::abs(jet.gradient[0]) < 1e-6 && jet.hessian.rows() == 1 &&
                  std::abs(jet.hessian(0, 0) - 2.0) < 1e-6,
              "Derivative GP jet must return consistent energy, gradient and "
              "Hessian predictions");
        std::cout << "Derivative-observation squared-exponential covariance "
                     "checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
