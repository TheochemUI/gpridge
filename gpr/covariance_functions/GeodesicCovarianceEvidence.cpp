// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "GeodesicCovarianceEvidence.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gpr {

namespace {

double evidenceDifference(double weight, const Eigen::VectorXd& modes,
                          const Eigen::VectorXd& target_coordinates_squared)
{
    double result = 0.0;
    for (Eigen::Index i = 0; i < modes.size(); ++i) {
        const double scaled = weight * modes(i);
        result += std::log1p(scaled) -
                  (scaled / (1.0 + scaled)) *
                      target_coordinates_squared(i);
    }
    return 0.5 * result;
}

double minimizeInterval(double left, double right,
                        const Eigen::VectorXd& modes,
                        const Eigen::VectorXd& target_coordinates_squared,
                        double& value)
{
    const double conjugate_golden_ratio =
        0.5 * (std::sqrt(5.0) - 1.0);
    double x_left =
        right - conjugate_golden_ratio * (right - left);
    double x_right =
        left + conjugate_golden_ratio * (right - left);
    double f_left =
        evidenceDifference(x_left, modes, target_coordinates_squared);
    double f_right =
        evidenceDifference(x_right, modes, target_coordinates_squared);

    while (left < x_left && x_left < x_right && x_right < right) {
        if (f_left <= f_right) {
            right = x_right;
            x_right = x_left;
            f_right = f_left;
            x_left =
                right - conjugate_golden_ratio * (right - left);
            f_left =
                evidenceDifference(x_left, modes,
                                   target_coordinates_squared);
        } else {
            left = x_left;
            x_left = x_right;
            f_left = f_right;
            x_right =
                left + conjugate_golden_ratio * (right - left);
            f_right =
                evidenceDifference(x_right, modes,
                                   target_coordinates_squared);
        }
    }

    const double midpoint = left + 0.5 * (right - left);
    value = evidenceDifference(midpoint, modes, target_coordinates_squared);
    return midpoint;
}

double selectWeightFromModes(
    const Eigen::VectorXd& all_modes,
    const Eigen::VectorXd& all_target_coordinates,
    Eigen::Index numerical_dimension)
{
    if (all_modes.size() != all_target_coordinates.size() ||
        !all_modes.allFinite() || !all_target_coordinates.allFinite() ||
        (all_modes.array() < 0.0).any()) {
        throw std::invalid_argument(
            "geodesic covariance evidence has invalid spectral factors");
    }
    const double spectral_scale =
        all_modes.size() > 0 ? all_modes.maxCoeff() : 0.0;
    const double roundoff =
        std::numeric_limits<double>::epsilon() *
        static_cast<double>(
            std::max<Eigen::Index>(1, numerical_dimension)) *
        spectral_scale;

    std::vector<double> retained_modes;
    std::vector<double> retained_target_coordinates_squared;
    retained_modes.reserve(static_cast<std::size_t>(all_modes.size()));
    retained_target_coordinates_squared.reserve(
        static_cast<std::size_t>(all_modes.size()));
    for (Eigen::Index i = 0; i < all_modes.size(); ++i) {
        if (all_modes(i) <= roundoff) continue;
        retained_modes.push_back(all_modes(i));
        retained_target_coordinates_squared.push_back(
            all_target_coordinates(i) * all_target_coordinates(i));
    }
    if (retained_modes.empty()) return 0.0;

    Eigen::Map<const Eigen::VectorXd> modes(
        retained_modes.data(),
        static_cast<Eigen::Index>(retained_modes.size()));
    Eigen::Map<const Eigen::VectorXd> target_coordinates_squared(
        retained_target_coordinates_squared.data(),
        static_cast<Eigen::Index>(
            retained_target_coordinates_squared.size()));

    std::vector<double> interval_boundaries{0.0};
    interval_boundaries.reserve(retained_modes.size() + 1);
    for (Eigen::Index i = 0; i < modes.size(); ++i) {
        if (target_coordinates_squared(i) <= 1.0) continue;
        const double stationary =
            (target_coordinates_squared(i) - 1.0) / modes(i);
        if (std::isfinite(stationary) && stationary > 0.0) {
            interval_boundaries.push_back(stationary);
        }
    }
    if (interval_boundaries.size() == 1) return 0.0;

    std::sort(interval_boundaries.begin(), interval_boundaries.end());
    interval_boundaries.erase(
        std::unique(interval_boundaries.begin(), interval_boundaries.end()),
        interval_boundaries.end());

    double best_weight = 0.0;
    double best_value = 0.0;
    for (double boundary: interval_boundaries) {
        const double boundary_value = evidenceDifference(
            boundary, modes, target_coordinates_squared);
        if (boundary_value < best_value) {
            best_value = boundary_value;
            best_weight = boundary;
        }
    }
    for (std::size_t i = 1; i < interval_boundaries.size(); ++i) {
        const double left = interval_boundaries[i - 1];
        const double right = interval_boundaries[i];
        if (!(right > left)) continue;
        double candidate_value = 0.0;
        const double candidate =
            minimizeInterval(left, right, modes,
                             target_coordinates_squared, candidate_value);
        if (candidate_value < best_value) {
            best_value = candidate_value;
            best_weight = candidate;
        }
    }
    return best_value < 0.0 ? best_weight : 0.0;
}

}  // namespace

double GeodesicCovarianceEvidence::selectWeight(
    const Eigen::MatrixXd& base_covariance,
    const Eigen::MatrixXd& unit_geodesic_covariance,
    const Eigen::VectorXd& standardized_targets)
{
    const Eigen::Index n = base_covariance.rows();
    if (n <= 0 || base_covariance.cols() != n ||
        unit_geodesic_covariance.rows() != n ||
        unit_geodesic_covariance.cols() != n ||
        standardized_targets.size() != n || !base_covariance.allFinite() ||
        !unit_geodesic_covariance.allFinite() ||
        !standardized_targets.allFinite()) {
        throw std::invalid_argument(
            "geodesic covariance evidence requires finite matching inputs");
    }

    const Eigen::MatrixXd geodesic =
        0.5 *
        (unit_geodesic_covariance + unit_geodesic_covariance.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(geodesic);
    if (eigensolver.info() != Eigen::Success) {
        throw std::runtime_error(
            "geodesic covariance evidence eigensolve failed");
    }

    const Eigen::VectorXd eigenvalues = eigensolver.eigenvalues();
    const double spectral_scale =
        eigenvalues.size() > 0 ? eigenvalues.cwiseAbs().maxCoeff() : 0.0;
    const double roundoff =
        std::numeric_limits<double>::epsilon() *
        static_cast<double>(std::max<Eigen::Index>(1, n)) * spectral_scale;
    if (eigenvalues.size() > 0 && eigenvalues.minCoeff() < -roundoff) {
        throw std::invalid_argument(
            "geodesic covariance evidence requires a positive-semidefinite "
            "component");
    }

    Eigen::Index rank = 0;
    for (Eigen::Index i = 0; i < eigenvalues.size(); ++i) {
        if (eigenvalues(i) > roundoff) ++rank;
    }
    if (rank == 0) return 0.0;
    Eigen::MatrixXd factors(n, rank);
    Eigen::Index column = 0;
    for (Eigen::Index i = 0; i < eigenvalues.size(); ++i) {
        if (eigenvalues(i) > roundoff) {
            factors.col(column++) =
                std::sqrt(eigenvalues(i)) * eigensolver.eigenvectors().col(i);
        }
    }
    return selectWeightFromFeatures(base_covariance, factors,
                                    standardized_targets);
}

double GeodesicCovarianceEvidence::selectWeightFromFeatures(
    const Eigen::MatrixXd& base_covariance,
    const Eigen::MatrixXd& unit_geodesic_features,
    const Eigen::VectorXd& standardized_targets)
{
    const Eigen::Index n = base_covariance.rows();
    if (n <= 0 || base_covariance.cols() != n ||
        unit_geodesic_features.rows() != n ||
        standardized_targets.size() != n || !base_covariance.allFinite() ||
        !unit_geodesic_features.allFinite() ||
        !standardized_targets.allFinite()) {
        throw std::invalid_argument(
            "geodesic covariance evidence requires finite matching inputs");
    }
    if (unit_geodesic_features.cols() == 0) return 0.0;

    const Eigen::MatrixXd base =
        0.5 * (base_covariance + base_covariance.transpose());
    Eigen::LLT<Eigen::MatrixXd> cholesky(base);
    if (cholesky.info() != Eigen::Success) {
        throw std::invalid_argument(
            "geodesic covariance evidence requires a positive-definite base");
    }

    const Eigen::MatrixXd whitened_features =
        cholesky.matrixL().solve(unit_geodesic_features);
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(whitened_features,
                                          Eigen::ComputeThinU);
    if (svd.info() != Eigen::Success) {
        throw std::runtime_error(
            "geodesic covariance evidence feature SVD failed");
    }
    const Eigen::VectorXd modes =
        svd.singularValues().array().square().matrix();
    const Eigen::VectorXd whitened_targets =
        cholesky.matrixL().solve(standardized_targets);
    const Eigen::VectorXd target_coordinates =
        svd.matrixU().transpose() * whitened_targets;
    return selectWeightFromModes(
        modes, target_coordinates,
        std::max(whitened_features.rows(), whitened_features.cols()));
}

}  // namespace gpr
