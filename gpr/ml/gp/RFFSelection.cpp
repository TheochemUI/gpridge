// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Held-out choice of the random-feature count. See RFFFeatureSelection.h.

#include "gpr/ml/RFFFeatureSelection.h"

#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../GaussianProcessRegression.h"
#include "../PhaseTimers.h"
#include "../RFFModel.h"

namespace gpr {
namespace {

std::int64_t gramBytes(std::int64_t rows)
{
    if (rows <= 0) return 0;
    constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
    if (rows > 1000000000LL) return kMax;
    if (rows > kMax / rows) return kMax;
    const std::int64_t squared = rows * rows;
    if (squared > kMax / 8) return kMax;
    return squared * 8;
}

int maxDenseOrder(std::uint64_t cap_bytes)
{
    if (cap_bytes < 8) return 0;
    const std::uint64_t limit = cap_bytes / 8;
    std::uint64_t lo = 0;
    std::uint64_t hi = 1;
    while (hi < 10000000ULL && hi <= limit / hi) hi *= 2;
    while (lo + 1 < hi) {
        const std::uint64_t mid = (lo + hi) / 2;
        if (mid <= limit / mid) lo = mid;
        else hi = mid;
    }
    return static_cast<int>(lo);
}

int largestPowerOfTwoAtMost(int limit)
{
    if (limit < 1) return 0;
    int features = 1;
    while (features <= limit / 2) features *= 2;
    return features;
}

int normalMatrixFeatureLimit(std::uint64_t cap_bytes)
{
    int features = 1;
    int best = 0;
    while (features > 0 &&
           static_cast<std::uint64_t>(features) *
                   static_cast<std::uint64_t>(features) * 8ull <=
               cap_bytes) {
        best = features;
        if (features > std::numeric_limits<int>::max() / 2) break;
        features *= 2;
    }
    return best;
}

double energyComponent(const Eigen::MatrixXd& energy, Eigen::Index row)
{
    if (row < 0 || energy.size() <= row)
        return std::numeric_limits<double>::quiet_NaN();
    if (energy.rows() == 1) return energy(0, row);
    if (energy.cols() == 1) return energy(row, 0);
    return std::numeric_limits<double>::quiet_NaN();
}

Observation takeRows(const Observation& source, const std::vector<int>& index)
{
    const int count = static_cast<int>(index.size());
    const Eigen::Index dimension = source.R.cols();
    Observation out;
    out.R.resize(count, dimension);
    const bool energy_is_row =
        source.E.rows() == 1 && source.E.cols() == source.R.rows();
    if (energy_is_row) out.E.resize(1, count);
    else out.E.resize(count, std::max<Eigen::Index>(1, source.E.cols()));
    out.G.resize(count, dimension);
    for (int i = 0; i < count; ++i) {
        const Eigen::Index row = index[static_cast<std::size_t>(i)];
        out.R.row(i) = source.R.row(row);
        out.G.row(i) = source.G.row(row);
        if (energy_is_row) out.E(0, i) = source.E(0, row);
        else out.E.row(i) = source.E.row(row);
    }
    return out;
}

double maxAbsEnergy(const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
                    Eigen::Index rows)
{
    if (rows <= 0 || left.size() < rows || right.size() < rows)
        return std::numeric_limits<double>::quiet_NaN();
    double worst = 0.0;
    for (Eigen::Index row = 0; row < rows; ++row) {
        const double diff =
            std::abs(energyComponent(left, row) - energyComponent(right, row));
        if (!std::isfinite(diff))
            return std::numeric_limits<double>::quiet_NaN();
        if (diff > worst) worst = diff;
    }
    return worst;
}

double maxAbsForce(const Eigen::MatrixXd& left, const Eigen::MatrixXd& right)
{
    if (left.rows() != right.rows() || left.cols() != right.cols() ||
        left.size() == 0)
        return std::numeric_limits<double>::quiet_NaN();
    double worst = 0.0;
    for (Eigen::Index row = 0; row < left.rows(); ++row) {
        for (Eigen::Index col = 0; col < left.cols(); ++col) {
            const double diff = std::abs(left(row, col) - right(row, col));
            if (!std::isfinite(diff))
                return std::numeric_limits<double>::quiet_NaN();
            if (diff > worst) worst = diff;
        }
    }
    return worst;
}

struct FeatureScore {
    bool finite = false;
    double max_energy_error = std::numeric_limits<double>::quiet_NaN();
    double max_force_error = std::numeric_limits<double>::quiet_NaN();
    double max_energy_oracle_error = std::numeric_limits<double>::quiet_NaN();
    double max_force_oracle_error = std::numeric_limits<double>::quiet_NaN();
    double exact_energy_oracle_error = std::numeric_limits<double>::quiet_NaN();
    double exact_force_oracle_error = std::numeric_limits<double>::quiet_NaN();
    std::string failure;
};

}  // namespace

RFFValidationPlan planRFFFeatureValidation(int n_geometries,
                                           int cartesian_dimension,
                                           std::uint64_t memory_cap_bytes)
{
    RFFValidationPlan plan;
    plan.full_geometries = n_geometries;
    plan.cartesian_dimension = cartesian_dimension;
    plan.memory_cap_bytes = static_cast<std::int64_t>(memory_cap_bytes);
    if (n_geometries < 0 || cartesian_dimension <= 0) return plan;

    const int rows_per_geometry = cartesian_dimension + 1;
    const std::int64_t full_rows =
        static_cast<std::int64_t>(n_geometries) * rows_per_geometry;
    plan.full_gram_bytes = gramBytes(full_rows);
    if (n_geometries < 2) {
        plan.deferred = true;
        return plan;
    }

    const int order_cap = maxDenseOrder(memory_cap_bytes);
    const int geometry_cap =
        rows_per_geometry > 0 ? order_cap / rows_per_geometry : 0;
    if (geometry_cap < 1) return plan;

    const bool full_fits = full_rows <= order_cap;
    int fit = 0;
    int holdout = 0;
    if (full_fits) {
        holdout = std::max(1, n_geometries / 4);
        fit = n_geometries - holdout;
        if (fit > geometry_cap) {
            fit = geometry_cap;
            holdout = n_geometries - fit;
        }
    } else {
        fit = std::min(n_geometries - 1, geometry_cap);
        holdout = n_geometries - fit;
    }
    if (fit < 1 || holdout < 1) return plan;

    const int joint_rows = fit * rows_per_geometry;
    const int full_design = n_geometries * rows_per_geometry;
    const int guard = std::min(joint_rows / 2, full_design / 2);
    const int feature_limit = largestPowerOfTwoAtMost(
        std::min(guard, normalMatrixFeatureLimit(memory_cap_bytes)));
    if (feature_limit < 1) return plan;

    plan.fit_geometries = fit;
    plan.holdout_geometries = holdout;
    plan.joint_rows = joint_rows;
    plan.feature_start = 1;
    plan.feature_limit = feature_limit;
    plan.exact_gram_bytes = gramBytes(joint_rows);
    plan.admissible = true;
    return plan;
}

std::vector<int> rffFarthestPointOrder(const Eigen::MatrixXd& positions)
{
    const int count = static_cast<int>(positions.rows());
    std::vector<int> order;
    order.reserve(static_cast<std::size_t>(std::max(count, 0)));
    if (count <= 0 || !positions.allFinite()) return order;

    std::vector<char> chosen(static_cast<std::size_t>(count), 0);
    std::vector<double> nearest(
        static_cast<std::size_t>(count),
        std::numeric_limits<double>::infinity());
    int current = 0;
    for (int placed = 0; placed < count; ++placed) {
        if (current < 0) break;
        order.push_back(current);
        chosen[static_cast<std::size_t>(current)] = 1;
        for (int candidate = 0; candidate < count; ++candidate) {
            if (chosen[static_cast<std::size_t>(candidate)]) continue;
            const double distance =
                (positions.row(candidate) - positions.row(current))
                    .squaredNorm();
            double& best = nearest[static_cast<std::size_t>(candidate)];
            if (distance < best) best = distance;
        }
        current = -1;
        double best = -1.0;
        for (int candidate = 0; candidate < count; ++candidate) {
            if (chosen[static_cast<std::size_t>(candidate)]) continue;
            const double distance = nearest[static_cast<std::size_t>(candidate)];
            if (distance > best) {
                best = distance;
                current = candidate;
            }
        }
    }
    return order;
}

std::string formatRFFFeatureSelection(const RFFFeatureSelection& report)
{
    if (!report.detail.empty()) return report.detail;
    std::ostringstream out;
    out << "RFF feature selection " << report.status << " D=" << report.features
        << " fit=" << report.fit_geometries
        << " holdout=" << report.holdout_geometries;
    return out.str();
}

namespace {

std::string sci(double value)
{
    std::ostringstream out;
    out.setf(std::ios::scientific);
    out.precision(6);
    out << value;
    return out.str();
}

}  // namespace

void GaussianProcessRegression::rffObservationNoise(
    double& energy_noise, double& gradient_noise) const
{
    const double sigma2_safe = (std::isfinite(sigma2) && sigma2 >= 0.0)
                                   ? sigma2
                                   : kRFFEnergyNoiseFloor;
    const double jitter_safe =
        (std::isfinite(jitter_sigma2) && jitter_sigma2 >= 0.0)
            ? jitter_sigma2
            : kRFFGradientNoiseFloor;
    energy_noise = std::max(sigma2_safe, kRFFEnergyNoiseFloor);
    gradient_noise = std::max(jitter_safe, kRFFGradientNoiseFloor);
}

Observation GaussianProcessRegression::rffResidualObservation(
    const Observation& training_data) const
{
    Observation residual = training_data;
    if (!zblPriorMeanActive()) return residual;
    for (Eigen::Index row = 0; row < residual.R.rows(); ++row) {
        double energy_mean = 0.0;
        Eigen::VectorXd gradient_mean;
        evaluatePriorMeanTargets(residual.R.row(row).transpose(), energy_mean,
                                 gradient_mean);
        if (residual.E.rows() > row && residual.E.cols() > 0)
            residual.E(row, 0) -= energy_mean;
        else if (residual.E.rows() == 1 && residual.E.cols() > row)
            residual.E(0, row) -= energy_mean;
        if (residual.G.rows() > row && residual.G.cols() == gradient_mean.size())
            residual.G.row(row) -= gradient_mean.transpose();
    }
    return residual;
}

Observation GaussianProcessRegression::rffStandardizedResidual(
    const Observation& training_data, double& energy_noise,
    double& gradient_noise) const
{
    rffObservationNoise(energy_noise, gradient_noise);
    Observation residual = rffResidualObservation(training_data);
    const double scale =
        (std::isfinite(y_scale_) && y_scale_ > 0.0) ? y_scale_ : 1.0;
    const double mean = std::isfinite(y_mean_) ? y_mean_ : 0.0;
    if (residual.E.size() > 0)
        residual.E = (residual.E.array() - mean) / scale;
    if (residual.G.size() > 0 && scale != 1.0) residual.G /= scale;
    const double scale_sq = scale * scale;
    energy_noise /= scale_sq;
    gradient_noise /= scale_sq;
    return residual;
}

void GaussianProcessRegression::rffUnstandardizePrediction(
    Observation& prediction) const
{
    const double scale =
        (std::isfinite(y_scale_) && y_scale_ > 0.0) ? y_scale_ : 1.0;
    const double mean = std::isfinite(y_mean_) ? y_mean_ : 0.0;
    if (scale == 1.0 && mean == 0.0) return;
    if (prediction.E.size() > 0)
        prediction.E = scale * prediction.E.array() + mean;
    if (prediction.G.size() > 0 && scale != 1.0) prediction.G *= scale;
}

void GaussianProcessRegression::buildValidatedRFFModel(
    const Observation& training_data, int features)
{
    double energy_noise = 0.0;
    double gradient_noise = 0.0;
    const Observation residual = rffStandardizedResidual(
        training_data, energy_noise, gradient_noise);
    rff_model_.build(*sexpat_cov_func, atoms_config, residual, features,
                     energy_noise, gradient_noise);
    rff_features_ = features;
    rff_standardized_targets_ = true;
    PhaseTimers::notePeak("rff_build");
}

void GaussianProcessRegression::logRFFFeatureSelection(
    const RFFFeatureSelection& report)
{
    log_man << formatRFFFeatureSelection(report) << "\n";
}

RFFFeatureSelection GaussianProcessRegression::selectRFFFeatures(
    const Observation& observation, std::uint64_t memory_cap_bytes)
{
    auto reject = [this](RFFFeatureSelection report) -> RFFFeatureSelection {
        report.accepted = false;
        report.deferred = false;
        report.features = 0;
        report.status = "rejected";
        if (report.detail.empty())
            report.detail = "RFF feature selection failed";
        rff_selection_ = report;
        logRFFFeatureSelection(report);
        throw RFFFeatureSelectionError(std::move(report));
    };

    RFFFeatureSelection report;
    report.memory_cap_bytes = static_cast<std::int64_t>(memory_cap_bytes);
    report.force_convergence_tolerance = kRFFForceConvergenceTolerance;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    report.max_energy_error = nan;
    report.max_force_error = nan;
    report.max_energy_oracle_error = nan;
    report.max_force_oracle_error = nan;
    report.exact_energy_oracle_error = nan;
    report.exact_force_oracle_error = nan;

    const bool valid_energy_vector =
        observation.R.rows() == 0
            ? observation.E.size() == 0
            : (observation.E.size() == observation.R.rows() &&
               (observation.E.rows() == 1 || observation.E.cols() == 1));
    if (observation.R.rows() < 0 || observation.R.cols() <= 0 ||
        observation.G.rows() != observation.R.rows() ||
        observation.G.cols() != observation.R.cols() || !valid_energy_vector ||
        !observation.R.allFinite() || !observation.E.allFinite() ||
        !observation.G.allFinite()) {
        report.detail =
            "RFF feature selection requires finite coordinates and one finite "
            "energy and matching gradient for every geometry";
        return reject(std::move(report));
    }
    if (atomic_environment_model_) {
        report.detail =
            "RFF feature selection does not apply to the atomic-environment "
            "model";
        return reject(std::move(report));
    }
    if (!sexpat_cov_func || !const_cov_fun || !lik_gaussian) {
        report.detail = "RFF feature selection requires an initialized GP";
        return reject(std::move(report));
    }
    if (ffPriorMeanActive()) {
        report.detail =
            "RFF feature selection does not support the Morse force-field "
            "prior; the random-feature model residualizes the ZBL prior only";
        return reject(std::move(report));
    }
    if (sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel()) {
        report.detail =
            "RFF feature selection requires the Cartesian Sexpat kernel";
        return reject(std::move(report));
    }
    if (use_correction_) {
        report.detail =
            "RFF feature selection does not apply the corrected-noise "
            "diagonal";
        return reject(std::move(report));
    }

    const int n_geometries = static_cast<int>(observation.R.rows());
    const int dimension = static_cast<int>(observation.R.cols());
    const RFFValidationPlan plan = planRFFFeatureValidation(
        n_geometries, dimension, memory_cap_bytes);
    report.full_geometries = plan.full_geometries;
    report.cartesian_dimension = plan.cartesian_dimension;
    report.fit_geometries = plan.fit_geometries;
    report.holdout_geometries = plan.holdout_geometries;
    report.joint_rows = plan.joint_rows;
    report.start_features = plan.feature_start;
    report.limit_features = plan.feature_limit;
    report.exact_gram_bytes = plan.exact_gram_bytes;
    report.full_gram_bytes = plan.full_gram_bytes;

    if (plan.deferred) {
        report.deferred = true;
        report.status = "deferred";
        report.detail =
            "RFF feature selection deferred: fewer than two geometries, "
            "exact posterior retained";
        rff_selection_ = report;
        logRFFFeatureSelection(report);
        return report;
    }
    if (!plan.admissible) {
        report.detail =
            "RFF feature selection refused: the memory cap cannot hold an "
            "overdetermined exact posterior for even one fit geometry with "
            "a hold-out (cap " +
            std::to_string(memory_cap_bytes) +
            " bytes, full Gram " + std::to_string(plan.full_gram_bytes) +
            " bytes). No feature count was installed.";
        return reject(std::move(report));
    }

    double energy_noise = 0.0;
    double gradient_noise = 0.0;
    rffObservationNoise(energy_noise, gradient_noise);
    report.energy_noise = energy_noise;
    report.gradient_noise = gradient_noise;
    const double sigma_g = std::sqrt(gradient_noise);
    const double sigma_e = std::sqrt(energy_noise);
    if (!(sigma_g > 0.0) || !(sigma_g < kRFFForceConvergenceTolerance) ||
        !(sigma_e > 0.0)) {
        report.detail =
            "RFF feature selection refused: the gradient noise standard "
            "deviation " +
            sci(sigma_g) +
            " eV/A is not strictly inside the force tolerance " +
            sci(kRFFForceConvergenceTolerance) +
            " eV/A, so no fraction of that tolerance is decision-safe. No "
            "feature count was installed.";
        return reject(std::move(report));
    }

    double fraction = rff_force_tol_fraction_;
    if (fraction == 0.0) fraction = sigma_g / kRFFForceConvergenceTolerance;
    if (!(fraction > 0.0) || !(fraction < 1.0)) {
        report.detail =
            "RFF feature selection refused: the force-tolerance fraction "
            "must be in (0, 1)";
        return reject(std::move(report));
    }
    report.force_tol_fraction = fraction;
    report.force_tolerance = fraction * kRFFForceConvergenceTolerance;
    report.energy_tolerance =
        fraction * sigma_e * (kRFFForceConvergenceTolerance / sigma_g);

    const std::vector<int> order = rffFarthestPointOrder(observation.R);
    if (static_cast<int>(order.size()) != n_geometries) {
        report.detail = "RFF feature selection could not order the geometries";
        return reject(std::move(report));
    }
    const std::vector<int> fit_index(
        order.begin(), order.begin() + plan.fit_geometries);
    const std::vector<int> hold_index(order.begin() + plan.fit_geometries,
                                      order.end());
    const Observation fit = takeRows(observation, fit_index);
    const Observation holdout = takeRows(observation, hold_index);

    GaussianProcessRegression exact;
    try {
        InputParameters parameters;
        exact.initialize(parameters, atoms_config);
        exact.setHssvdBackend(false);
        exact.setDescriptorPredictor(false);
        exact.setDisableOutputNormalization(disable_output_normalization_);
        exact.y_mean_ = y_mean_;
        exact.y_scale_ = y_scale_;
        exact.y_mean_frozen_ = true;
        exact.report_level = 0;
        auto& kernel = exact.getSexpAtCovarianceFunction();
        const auto& source_kernel = getSexpAtCovarianceFunction();
        kernel.setMagnSigma2(source_kernel.getMagnSigma2());
        if (kernel.getLengthScaleRef().size() !=
            source_kernel.getLengthScaleRef().size()) {
            report.detail =
                "RFF feature selection could not copy the length scales";
            return reject(std::move(report));
        }
        kernel.getLengthScaleRef() = source_kernel.getLengthScaleRef();
        exact.getConstantCovarianceFunction().setConstSigma2(
            getConstantCovarianceFunction().getConstSigma2());
        if (zblPriorMeanActive()) exact.setUseZBLPriorMean(true);
        if (exact.setLikelihoodNoiseVariance(energy_noise) ==
            LikelihoodNoiseVarianceUpdate::Invalid) {
            report.detail =
                "RFF feature selection could not set the validation noise";
            return reject(std::move(report));
        }
        exact.setJitterSigma2(0.0);
        exact.updateModelWithFullData(fit);
    } catch (const RFFFeatureSelectionError&) {
        throw;
    } catch (const std::exception& ex) {
        report.detail = std::string("exact validation posterior failed: ") +
                        ex.what();
        return reject(std::move(report));
    }

    const double scale =
        (std::isfinite(y_scale_) && y_scale_ > 0.0) ? y_scale_ : 1.0;
    const double scale_sq = scale * scale;
    const double train_energy_noise = energy_noise / scale_sq;
    const double train_gradient_noise = gradient_noise / scale_sq;
    if (exact.R_matrix.rows() != plan.joint_rows ||
        exact.energy_and_gradient.size() != plan.joint_rows) {
        report.detail =
            "exact validation posterior did not assemble the fit design";
        return reject(std::move(report));
    }
    Eigen::MatrixXd covariance;
    exact.evaluateTrainingCovarianceMatrix(exact.R_matrix, exact.R_indices,
                                           covariance, true);
    if (covariance.rows() != plan.joint_rows ||
        covariance.cols() != plan.joint_rows) {
        report.detail = "exact validation Gram has the wrong order";
        return reject(std::move(report));
    }
    const Eigen::Index energy_rows = fit.R.rows();
    const Eigen::Index gradient_rows =
        energy_rows * static_cast<Eigen::Index>(dimension);
    covariance.diagonal().segment(energy_rows, gradient_rows).array() +=
        (train_gradient_noise - train_energy_noise);
    Eigen::LLT<Eigen::MatrixXd> factor(covariance);
    if (factor.info() != Eigen::Success) {
        report.detail =
            "exact validation Gram is not positive definite under the "
            "random-feature noise; no feature count was installed";
        return reject(std::move(report));
    }
    Eigen::VectorXd alpha = factor.solve(exact.energy_and_gradient);
    if (exact.hasTrainingPermutation())
        exact.a = exact.permuteTrainingVector(alpha);
    else
        exact.a = std::move(alpha);

    double standardized_energy_noise = 0.0;
    double standardized_gradient_noise = 0.0;
    const Observation standardized_fit = rffStandardizedResidual(
        fit, standardized_energy_noise, standardized_gradient_noise);

    std::ostringstream tried;
    tried << "RFF feature selection";
    bool any = false;
    for (int features = plan.feature_start; features <= plan.feature_limit;
         features *= 2) {
        FeatureScore score;
        try {
            RFFModel model;
            model.build(*sexpat_cov_func, atoms_config, standardized_fit,
                        features, standardized_energy_noise,
                        standardized_gradient_noise);
            Observation random_feature;
            random_feature.R = holdout.R;
            model.calculatePotential(random_feature);
            rffUnstandardizePrediction(random_feature);
            addPriorMeanToObservation(random_feature);

            Observation reference;
            reference.R = holdout.R;
            exact.calculatePotentialDispatched(reference);

            score.max_energy_error = maxAbsEnergy(
                random_feature.E, reference.E, holdout.R.rows());
            score.max_force_error =
                maxAbsForce(random_feature.G, reference.G);
            score.max_energy_oracle_error = maxAbsEnergy(
                random_feature.E, holdout.E, holdout.R.rows());
            score.max_force_oracle_error =
                maxAbsForce(random_feature.G, holdout.G);
            score.exact_energy_oracle_error =
                maxAbsEnergy(reference.E, holdout.E, holdout.R.rows());
            score.exact_force_oracle_error =
                maxAbsForce(reference.G, holdout.G);
            score.finite = std::isfinite(score.max_energy_error) &&
                           std::isfinite(score.max_force_error);
        } catch (const std::exception& ex) {
            score.failure = ex.what();
        }

        report.max_energy_error = score.max_energy_error;
        report.max_force_error = score.max_force_error;
        report.max_energy_oracle_error = score.max_energy_oracle_error;
        report.max_force_oracle_error = score.max_force_oracle_error;
        report.exact_energy_oracle_error = score.exact_energy_oracle_error;
        report.exact_force_oracle_error = score.exact_force_oracle_error;

        if (any) tried << ";";
        any = true;
        tried << " D=" << features << " energy=" << sci(score.max_energy_error)
              << " force=" << sci(score.max_force_error);
        if (!score.failure.empty()) tried << " build_failed";

        const bool meets =
            score.finite && score.max_energy_error <= report.energy_tolerance &&
            score.max_force_error <= report.force_tolerance;
        if (meets) {
            report.accepted = true;
            report.features = features;
            report.status = "accepted";
            tried << " accepted";
            tried << " fraction=" << sci(report.force_tol_fraction)
                  << " energy_tol=" << sci(report.energy_tolerance)
                  << " force_tol=" << sci(report.force_tolerance)
                  << " fit=" << report.fit_geometries
                  << " holdout=" << report.holdout_geometries
                  << " gram_bytes=" << report.exact_gram_bytes
                  << " cap_bytes=" << report.memory_cap_bytes
                  << " oracle_rff_energy=" << sci(score.max_energy_oracle_error)
                  << " oracle_rff_force=" << sci(score.max_force_oracle_error)
                  << " oracle_exact_energy="
                  << sci(score.exact_energy_oracle_error)
                  << " oracle_exact_force="
                  << sci(score.exact_force_oracle_error);
            report.detail = tried.str();
            rff_selection_ = report;
            logRFFFeatureSelection(report);
            return report;
        }
        if (features > plan.feature_limit / 2) break;
    }

    tried << " rejected: held-out RFF-vs-exact error stayed above energy "
          << sci(report.energy_tolerance) << " eV and force "
          << sci(report.force_tolerance)
          << " eV/A through D=" << plan.feature_limit
          << ". No feature count was installed.";
    report.detail = tried.str();
    report.features = 0;
    return reject(std::move(report));
}

}  // namespace gpr
