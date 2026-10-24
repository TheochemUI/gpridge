// SPDX-License-Identifier: MIT
#include "DerivativeObservationKernel.h"
#include "MolecularStationarity.h"
#include "gpr/potentials/CbeMethaneOracle.h"
#include "gpr/quantum/MolecularRingRate.h"

#include <Eigen/SVD>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
using Json = nlohmann::json;

namespace {
constexpr double hartree = 27.211386245988;
constexpr double bohr = 0.529177210903;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

struct PairFeature {
    Eigen::Index first{};
    Eigen::Index second{};
};

struct InternalSample {
    V q;
    V gradient;
    M hessian;
};

class InverseDistanceChart {
public:
    explicit InverseDistanceChart(const V& reference)
        : reference_(reference), referenceDistances_(primitive(reference))
    {
        if (reference_.size() != 18 || !reference_.allFinite()) {
            throw std::invalid_argument("CBE inverse-distance chart requires six finite atoms");
        }
        const M cartesianJacobian = primitiveJacobian(reference_);
        Eigen::JacobiSVD<M> svd(cartesianJacobian, Eigen::ComputeFullU);
        if (svd.info() != Eigen::Success || svd.singularValues().size() < 12 ||
            !(svd.singularValues()[11] >
              128.0 * std::numeric_limits<double>::epsilon() *
                  svd.singularValues()[0] * 18.0)) {
            throw std::runtime_error("Inverse-distance chart does not resolve twelve internal coordinates");
        }
        basis_ = svd.matrixU().leftCols(12);
    }

    [[nodiscard]] V coordinates(const V& x) const
    {
        return basis_.transpose() * (primitive(x) - referenceDistances_);
    }

    [[nodiscard]] InternalSample transform(const V& x, double energy,
                                           const V& cartesianGradient,
                                           const M& cartesianHessian) const
    {
        const M jacobian = basis_.transpose() * primitiveJacobian(x);
        Eigen::JacobiSVD<M> svd(jacobian, Eigen::ComputeThinU | Eigen::ComputeThinV);
        if (svd.info() != Eigen::Success || svd.singularValues().size() != 12 ||
            !(svd.singularValues()[11] >
              128.0 * std::numeric_limits<double>::epsilon() *
                  svd.singularValues()[0] * 18.0)) {
            throw std::runtime_error("Inverse-distance chart Jacobian is rank deficient");
        }
        const M inverse = svd.matrixV() *
            svd.singularValues().cwiseInverse().asDiagonal() *
            svd.matrixU().transpose();
        const V gradient = inverse.transpose() * cartesianGradient;
        const auto primitiveSecond = primitiveHessians(x);
        M coordinateCurvature = M::Zero(18, 18);
        for (Eigen::Index feature = 0; feature < 15; ++feature) {
            const M second = primitiveSecond[static_cast<std::size_t>(feature)];
            for (Eigen::Index coordinate = 0; coordinate < 12; ++coordinate) {
                coordinateCurvature.noalias() +=
                    (gradient[coordinate] * basis_(feature, coordinate)) * second;
            }
        }
        const M hessian = inverse.transpose() *
            (cartesianHessian - coordinateCurvature) * inverse;
        if (!gradient.allFinite() || !hessian.allFinite() ||
            !std::isfinite(energy)) {
            throw std::runtime_error("Internal-coordinate derivative transform is nonfinite");
        }
        return {coordinates(x), gradient, 0.5 * (hessian + hessian.transpose())};
    }

    [[nodiscard]] M cartesianHessian(const V& x, const V& internalGradient,
                                     const M& internalHessian) const
    {
        const M jacobian = basis_.transpose() * primitiveJacobian(x);
        const auto primitiveSecond = primitiveHessians(x);
        M result = jacobian.transpose() * internalHessian * jacobian;
        for (Eigen::Index feature = 0; feature < 15; ++feature) {
            double coefficient = 0.0;
            for (Eigen::Index coordinate = 0; coordinate < 12; ++coordinate) {
                coefficient += basis_(feature, coordinate) * internalGradient[coordinate];
            }
            result.noalias() += coefficient * primitiveSecond[static_cast<std::size_t>(feature)];
        }
        return 0.5 * (result + result.transpose());
    }

private:
    static std::vector<PairFeature> pairs()
    {
        std::vector<PairFeature> result;
        for (Eigen::Index i = 0; i < 6; ++i) {
            for (Eigen::Index j = i + 1; j < 6; ++j) result.push_back({i, j});
        }
        return result;
    }

    static V primitive(const V& x)
    {
        if (x.size() != 18 || !x.allFinite()) {
            throw std::invalid_argument("Inverse-distance coordinates require eighteen finite values");
        }
        const auto featurePairs = pairs();
        V result(15);
        for (std::size_t k = 0; k < featurePairs.size(); ++k) {
            const auto pair = featurePairs[k];
            const Eigen::Vector3d delta = x.segment<3>(3 * pair.first) -
                                          x.segment<3>(3 * pair.second);
            const double distance = delta.norm();
            if (!(distance > 1e-8) || !std::isfinite(distance)) {
                throw std::domain_error("Inverse-distance chart contains a collision");
            }
            result[static_cast<Eigen::Index>(k)] = 1.0 / distance;
        }
        return result;
    }

    static M primitiveJacobian(const V& x)
    {
        const auto featurePairs = pairs();
        M result = M::Zero(15, 18);
        for (std::size_t k = 0; k < featurePairs.size(); ++k) {
            const auto pair = featurePairs[k];
            const Eigen::Vector3d delta = x.segment<3>(3 * pair.first) -
                                          x.segment<3>(3 * pair.second);
            const double r2 = delta.squaredNorm();
            const double r = std::sqrt(r2);
            if (!(r > 1e-8) || !std::isfinite(r)) {
                throw std::domain_error("Inverse-distance Jacobian contains a collision");
            }
            const Eigen::Vector3d derivative = -delta / (r2 * r);
            result.block<1, 3>(static_cast<Eigen::Index>(k), 3 * pair.first) = derivative.transpose();
            result.block<1, 3>(static_cast<Eigen::Index>(k), 3 * pair.second) = -derivative.transpose();
        }
        return result;
    }

    static std::vector<M> primitiveHessians(const V& x)
    {
        const auto featurePairs = pairs();
        std::vector<M> result(15, M::Zero(18, 18));
        for (std::size_t k = 0; k < featurePairs.size(); ++k) {
            const auto pair = featurePairs[k];
            const Eigen::Vector3d delta = x.segment<3>(3 * pair.first) -
                                          x.segment<3>(3 * pair.second);
            const double r2 = delta.squaredNorm();
            const double r = std::sqrt(r2);
            if (!(r > 1e-8) || !std::isfinite(r)) {
                throw std::domain_error("Inverse-distance Hessian contains a collision");
            }
            const M block = -M::Identity(3, 3) / (r2 * r) +
                3.0 * (delta * delta.transpose()) / (r2 * r2 * r);
            M& hessian = result[k];
            hessian.block<3, 3>(3 * pair.first, 3 * pair.first) = block;
            hessian.block<3, 3>(3 * pair.second, 3 * pair.second) = block;
            hessian.block<3, 3>(3 * pair.first, 3 * pair.second) = -block;
            hessian.block<3, 3>(3 * pair.second, 3 * pair.first) = -block;
        }
        return result;
    }

    V reference_;
    V referenceDistances_;
    M basis_;
};

DerivativeObservation observation(const V& q, int first = -1, int second = -1)
{
    std::vector<unsigned char> orders(static_cast<std::size_t>(q.size()), 0);
    if (first >= 0) ++orders.at(static_cast<std::size_t>(first));
    if (second >= 0) ++orders.at(static_cast<std::size_t>(second));
    return {q, std::move(orders)};
}

std::vector<std::size_t> spaced(std::size_t count, std::size_t total)
{
    std::vector<std::size_t> result;
    result.reserve(count);
    for (std::size_t k = 0; k < count; ++k) result.push_back(k * total / count);
    return result;
}
}  // namespace

int main(int argc, char** argv)
{
    try {
        require(argc == 8,
                "Expected CBE-library ring.json native-path.json T V/G-count H-count output.json");
        std::ifstream ringFile(argv[2]);
        std::ifstream referenceFile(argv[3]);
        require(static_cast<bool>(ringFile) && static_cast<bool>(referenceFile),
                "Cannot open ring or native rate reference");
        const Json ring = Json::parse(ringFile);
        const Json reference = Json::parse(referenceFile);
        const double temperature = std::stod(argv[4]);
        const std::size_t energyGradientSites = std::stoul(argv[5]);
        const std::size_t hessianSites = std::stoul(argv[6]);
        require(temperature > 0.0 && energyGradientSites > 1 && hessianSites > 1,
                "Positive temperature and multiple training sites required");
        const std::size_t n = ring.at("positions_bohr").size();
        require(n >= 8 && n % 2 == 0 && energyGradientSites <= n && hessianSites <= n,
                "Ring and training counts are inconsistent");
        std::vector<V> positions;
        positions.reserve(n);
        for (const auto& row : ring.at("positions_bohr")) {
            const auto values = row.get<std::vector<double>>();
            require(values.size() == 18, "CBE ring frame has the wrong coordinate dimension");
            positions.emplace_back(Eigen::Map<const V>(values.data(), 18));
        }
        const auto& constants = ring.at("constants");
        const auto massValues = constants.at("masses_electron").get<std::vector<double>>();
        require(massValues.size() == 18, "CBE mass vector has the wrong dimension");
        const V masses = Eigen::Map<const V>(massValues.data(), 18);
        const double kb = constants.at("boltzmann_Ha_per_K").get<double>();
        const double beta = 1.0 / (kb * temperature);
        const double nativeKappa = reference.at("kappa").get<double>();
        const double publishedKappa = reference.at("published_reference_kappa").get<double>();

        gpr::potentials::CbeMethaneOracle oracle(argv[1]);
        PathPotential potential;
        potential.evaluate = [&](const V& x) { return oracle.evaluate(x); };
        const std::size_t referenceIndex = static_cast<std::size_t>(std::max_element(
            positions.begin(), positions.end(), [&](const V& left, const V& right) {
                return oracle.energy(left) < oracle.energy(right);
            }) - positions.begin());
        InverseDistanceChart chart(positions[referenceIndex]);

        std::vector<PotentialEvaluation> values;
        std::vector<M> cartesianHessians;
        std::vector<InternalSample> internal;
        values.reserve(n);
        cartesianHessians.reserve(n);
        internal.reserve(n);
        for (const V& x : positions) {
            const auto value = oracle.evaluate(x);
            const M hessian = gpr::quantum::bench::nativeForceHessian(x, potential, 1e-3);
            values.push_back(value);
            cartesianHessians.push_back(hessian);
            internal.push_back(chart.transform(x, value.energy, value.gradient, hessian));
        }

        const InternalSample& meanReference = internal[referenceIndex];
        std::vector<std::size_t> energyGradientSelection =
            spaced(energyGradientSites, n);
        std::vector<std::size_t> hessianSelection = spaced(hessianSites, n);
        if (std::find(hessianSelection.begin(), hessianSelection.end(), referenceIndex) ==
            hessianSelection.end()) {
            const auto replace = std::min_element(hessianSelection.begin(), hessianSelection.end(),
                [&](std::size_t left, std::size_t right) {
                    const auto circular = [&](std::size_t index) {
                        const auto direct = index > referenceIndex ? index - referenceIndex : referenceIndex - index;
                        return std::min(direct, n - direct);
                    };
                    return circular(left) < circular(right);
                });
            *replace = referenceIndex;
            std::sort(hessianSelection.begin(), hessianSelection.end());
        }
        if (std::find(energyGradientSelection.begin(), energyGradientSelection.end(), referenceIndex) ==
            energyGradientSelection.end()) {
            const auto replace = std::min_element(energyGradientSelection.begin(), energyGradientSelection.end(),
                [&](std::size_t left, std::size_t right) {
                    const auto circular = [&](std::size_t index) {
                        const auto direct = index > referenceIndex ? index - referenceIndex : referenceIndex - index;
                        return std::min(direct, n - direct);
                    };
                    return circular(left) < circular(right);
                });
            *replace = referenceIndex;
            std::sort(energyGradientSelection.begin(), energyGradientSelection.end());
        }

        const Eigen::Index d = 12;
        std::vector<DerivativeObservation> observations;
        std::vector<double> targets;
        std::vector<double> baseLengthScales(static_cast<std::size_t>(d), 0.0);
        std::vector<double> coordinateStandardDeviations(static_cast<std::size_t>(d), 0.0);
        double coordinateVarianceSum = 0.0;
        for (Eigen::Index coordinate = 0; coordinate < d; ++coordinate) {
            double mean = 0.0;
            for (const auto& sample : internal) mean += sample.q[coordinate] / static_cast<double>(n);
            double variance = 0.0;
            for (const auto& sample : internal) variance += std::pow(sample.q[coordinate] - mean, 2) / static_cast<double>(n);
            coordinateStandardDeviations[static_cast<std::size_t>(coordinate)] = std::sqrt(variance);
            coordinateVarianceSum += variance;
        }
        const double isotropicLengthScale =
            std::sqrt(coordinateVarianceSum / static_cast<double>(d));
        require(isotropicLengthScale > 1e-8 && std::isfinite(isotropicLengthScale),
                "Internal-coordinate path has no resolved variation");
        std::fill(baseLengthScales.begin(), baseLengthScales.end(), isotropicLengthScale);
        double energyMinimum = values.front().energy, energyMaximum = values.front().energy;
        for (const auto& value : values) {
            energyMinimum = std::min(energyMinimum, value.energy);
            energyMaximum = std::max(energyMaximum, value.energy);
        }
        const double energyScale = std::max(energyMaximum - energyMinimum, 1e-5);
        const double signalVariance = energyScale * energyScale;
        auto append = [&](DerivativeObservation item, double residual) {
            observations.push_back(std::move(item));
            targets.push_back(residual);
        };
        for (const std::size_t index : energyGradientSelection) {
            const auto& sample = internal[index];
            const V delta = sample.q - meanReference.q;
            append(observation(sample.q),
                   values[index].energy - values[referenceIndex].energy -
                       meanReference.gradient.dot(delta) -
                       0.5 * delta.dot(meanReference.hessian * delta));
            const V meanGradient = meanReference.gradient + meanReference.hessian * delta;
            for (Eigen::Index coordinate = 0; coordinate < d; ++coordinate) {
                append(observation(sample.q, static_cast<int>(coordinate)),
                       sample.gradient[coordinate] - meanGradient[coordinate]);
            }
        }
        for (const std::size_t index : hessianSelection) {
            const auto& sample = internal[index];
            for (Eigen::Index row = 0; row < d; ++row) {
                for (Eigen::Index column = row; column < d; ++column) {
                    append(observation(sample.q, static_cast<int>(row), static_cast<int>(column)),
                           sample.hessian(row, column) - meanReference.hessian(row, column));
                }
            }
        }
        V trainingValues(static_cast<Eigen::Index>(targets.size()));
        for (std::size_t k = 0; k < targets.size(); ++k) trainingValues[static_cast<Eigen::Index>(k)] = targets[k];

        double bestLikelihood = -std::numeric_limits<double>::infinity();
        double bestLengthMultiplier = 0.0;
        double bestNoiseFraction = 0.0;
        std::unique_ptr<DenseDerivativeGaussianProcess> model;
        constexpr double lengthMultipliers[] = {0.25, 0.5, 1.0, 2.0, 4.0};
        constexpr double noiseFractions[] = {1e-3, 1e-2, 1e-1};
        for (const double noiseFraction : noiseFractions) {
            for (const double multiplier : lengthMultipliers) {
                V lengths(d);
                for (Eigen::Index coordinate = 0; coordinate < d; ++coordinate) {
                    lengths[coordinate] = multiplier * baseLengthScales[static_cast<std::size_t>(coordinate)];
                }
                V noise(trainingValues.size());
                for (std::size_t row = 0; row < observations.size(); ++row) {
                    double priorDerivativeScale = signalVariance;
                    for (Eigen::Index coordinate = 0; coordinate < d; ++coordinate) {
                        const unsigned char order = observations[row].orders[static_cast<std::size_t>(coordinate)];
                        priorDerivativeScale *= std::pow(1.0 / (lengths[coordinate] * lengths[coordinate]), order);
                    }
                    noise[static_cast<Eigen::Index>(row)] = noiseFraction * noiseFraction * priorDerivativeScale;
                }
                auto candidate = std::make_unique<DenseDerivativeGaussianProcess>(lengths, signalVariance);
                candidate->fit(observations, trainingValues, noise);
                if (candidate->logMarginalLikelihood() > bestLikelihood) {
                    bestLikelihood = candidate->logMarginalLikelihood();
                    bestLengthMultiplier = multiplier;
                    bestNoiseFraction = noiseFraction;
                    model = std::move(candidate);
                }
            }
        }
        require(static_cast<bool>(model), "Derivative GP hyperparameter selection failed");

        std::vector<M> predictedHessians;
        std::vector<M> posteriorInternalHessians;
        std::vector<M> nativeInternalHessians;
        std::vector<double> hessianErrors;
        predictedHessians.reserve(n);
        posteriorInternalHessians.reserve(n);
        nativeInternalHessians.reserve(n);
        hessianErrors.reserve(n);
        for (std::size_t bead = 0; bead < n; ++bead) {
            const V delta = internal[bead].q - meanReference.q;
            const V meanGradient = meanReference.gradient + meanReference.hessian * delta;
            const M& meanHessian = meanReference.hessian;
            V predictedGradient(d);
            for (Eigen::Index coordinate = 0; coordinate < d; ++coordinate) {
                predictedGradient[coordinate] = meanGradient[coordinate] +
                    model->predict(observation(internal[bead].q, static_cast<int>(coordinate))).mean;
            }
            M predictedInternalHessian(d, d);
            for (Eigen::Index row = 0; row < d; ++row) {
                for (Eigen::Index column = row; column < d; ++column) {
                    const double value = meanHessian(row, column) +
                        model->predict(observation(internal[bead].q, static_cast<int>(row),
                                                   static_cast<int>(column))).mean;
                    predictedInternalHessian(row, column) = value;
                    predictedInternalHessian(column, row) = value;
                }
            }
            const M physical = chart.cartesianHessian(
                positions[bead], predictedGradient, predictedInternalHessian);
            posteriorInternalHessians.push_back(predictedInternalHessian);
            nativeInternalHessians.push_back(internal[bead].hessian);
            predictedHessians.push_back(physical);
            hessianErrors.push_back((predictedInternalHessian - internal[bead].hessian).norm() /
                                    std::max(internal[bead].hessian.norm(), 1e-14));
        }
        double trainingHessianError = 0.0;
        double maximumPredictedHessianNorm = 0.0;
        double maximumNativeHessianNorm = 0.0;
        for (const std::size_t index : hessianSelection) {
            trainingHessianError = std::max(trainingHessianError, hessianErrors[index]);
        }
        for (const M& hessian : posteriorInternalHessians) {
            maximumPredictedHessianNorm = std::max(maximumPredictedHessianNorm, hessian.norm());
        }
        for (const M& hessian : nativeInternalHessians) {
            maximumNativeHessianNorm = std::max(maximumNativeHessianNorm, hessian.norm());
        }

        const auto nativeRate = molecularRingFluctuations(
            positions, masses, cartesianHessians, beta, 1.0);
        std::vector<double> sortedHessianErrors = hessianErrors;
        std::sort(sortedHessianErrors.begin(), sortedHessianErrors.end());
        const double medianHessianError = sortedHessianErrors[sortedHessianErrors.size() / 2];
        Json result{{"method", "direct mixed energy-gradient-hessian squared-exponential GP in a nonredundant inverse-distance chart"},
            {"scope", "fixed native instanton ring; direct GP prediction of the Hessian prefactor"},
            {"temperature_K", temperature}, {"beads", n},
            {"energy_gradient_training_sites", energyGradientSelection},
            {"hessian_training_sites", hessianSelection},
            {"direct_observation_rows", observations.size()},
            {"base_length_scales", baseLengthScales},
            {"ring_coordinate_standard_deviations", coordinateStandardDeviations},
            {"log_marginal_likelihood", bestLikelihood},
            {"length_scale_multiplier", bestLengthMultiplier},
            {"noise_fraction", bestNoiseFraction},
            {"median_internal_hessian_relative_error", medianHessianError},
            {"maximum_training_hessian_relative_error", trainingHessianError},
            {"mean_internal_hessian_relative_error",
                std::accumulate(hessianErrors.begin(), hessianErrors.end(), 0.0) / static_cast<double>(n)},
            {"maximum_predicted_internal_hessian_norm", maximumPredictedHessianNorm},
            {"maximum_native_internal_hessian_norm", maximumNativeHessianNorm},
            {"native_kappa", nativeKappa},
            {"published_kappa", publishedKappa},
            {"native_negative_modes", nativeRate.negativeModes},
            {"native_phase_overlap", nativeRate.phaseOverlap},
            {"new_native_gradient_calls", oracle.gradientCalls()},
            {"native_energy_calls", oracle.energyCalls()},
            {"predicted_rate_computed", false},
            {"rate_scope", "The action, path and reactant partition are held at the native calculation; only the ring Hessian prefactor is replaced."}};
        try {
            const auto gpRate = molecularRingFluctuations(
                positions, masses, predictedHessians, beta, 1.0);
            const double logPrefactorRatio =
                gpRate.logVibrationalPartition - nativeRate.logVibrationalPartition;
            const double predictedKappa = nativeKappa * std::exp(logPrefactorRatio);
            result["predicted_rate_computed"] = true;
            result["predicted_kappa"] = predictedKappa;
            result["relative_error_to_native"] = predictedKappa / nativeKappa - 1.0;
            result["relative_error_to_published"] = predictedKappa / publishedKappa - 1.0;
            result["log_prefactor_ratio_to_native"] = logPrefactorRatio;
            result["predicted_negative_modes"] = gpRate.negativeModes;
            result["predicted_phase_overlap"] = gpRate.phaseOverlap;
        } catch (const std::exception& error) {
            result["rate_failure"] = error.what();
        }
        std::ofstream output(argv[7]);
        output << result.dump(2) << '\n';
        output.close();
        require(static_cast<bool>(output), "Cannot retain direct Hessian GP result");
        std::cout << result.dump(2) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
