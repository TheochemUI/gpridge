// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "GaussianTwistedRestriction.h"

namespace gpr::quantum {
// A branch is a positive Gaussian integral on a constrained whole-band
// action. Physical coordinates remain fixed; integrated chart coordinates
// require explicit quadrature and coarea supplied by the caller.
struct ConstrainedQuantumBandBranch {
    double action{};
    gaussian::TwistedRestrictedResult fluctuations;
    Eigen::Index physicalCodimension{};
    Eigen::Index integratedChartDimensions{};
    double quadratureWeight{};
    double logCoareaJacobian{};
};

namespace constrained_quantum_band_detail {
inline Eigen::Index fullDimension(
    const gaussian::TwistedRestrictedResult& fluctuations)
{
    if (fluctuations.dimension <= 0 || fluctuations.codimension <= 0 ||
        fluctuations.dimension >
            std::numeric_limits<Eigen::Index>::max() - fluctuations.codimension)
        throw std::invalid_argument(
            "Resolved positive constrained-band dimensions required");
    return fluctuations.dimension + fluctuations.codimension;
}

inline void validateShape(const ConstrainedQuantumBandBranch& branch)
{
    fullDimension(branch.fluctuations);
    if (!std::isfinite(branch.action) || branch.physicalCodimension < 0 ||
        branch.integratedChartDimensions < 0 ||
        branch.physicalCodimension > branch.fluctuations.codimension ||
        branch.integratedChartDimensions !=
            branch.fluctuations.codimension - branch.physicalCodimension ||
        !(branch.quadratureWeight > 0.) ||
        !std::isfinite(branch.quadratureWeight) ||
        !std::isfinite(branch.logCoareaJacobian))
        throw std::invalid_argument(
            "Finite constrained-band action, explicit chart dimensions, "
            "positive weight and coarea required");
}
}  // namespace constrained_quantum_band_detail

// Columns are physical constraint covectors in the full mass-coordinate
// band. Delta(C^T q-s) contributes det(C^T C)^(-1/2) relative to an
// orthonormal constraint plane. No phase range or phase Jacobian is inferred.
inline double affineQuantumBandLogCoarea(
    const Eigen::MatrixXd& constraintGradients)
{
    const auto rows = constraintGradients.rows(),
               columns = constraintGradients.cols();
    if (columns <= 0 || rows < columns || !constraintGradients.allFinite())
        throw std::invalid_argument(
            "Finite independent full-band constraint covectors required");
    Eigen::MatrixXd scaled(rows, columns);
    double logScale = 0.;
    for (Eigen::Index column = 0; column < columns; ++column) {
        const double norm = constraintGradients.col(column).stableNorm();
        if (!(norm > 0.) || !std::isfinite(norm))
            throw std::invalid_argument(
                "Nonzero finite constraint covectors required");
        scaled.col(column) = constraintGradients.col(column) / norm;
        logScale += std::log(norm);
    }
    const Eigen::MatrixXd gram = scaled.transpose() * scaled;
    const Eigen::LLT<Eigen::MatrixXd> factor(gram);
    if (factor.info() != Eigen::Success)
        throw std::invalid_argument(
            "Independent full-band constraint covectors required");
    const Eigen::VectorXd diagonal =
        factor.matrixL().toDenseMatrix().diagonal();
    const double tolerance =
        std::sqrt(128. * std::numeric_limits<double>::epsilon() * columns);
    if (!diagonal.allFinite() || (diagonal.array() <= tolerance).any())
        throw std::invalid_argument(
            "Numerically resolved independent constraint covectors required");
    const double result = -logScale - diagonal.array().log().sum();
    if (!std::isfinite(result))
        throw std::overflow_error("Unrepresentable constraint coarea");
    return result;
}

inline ConstrainedQuantumBandBranch constrainedQuantumBandBranch(
    double action, const gaussian::TwistedRestrictedResult& fluctuations,
    Eigen::Index physicalCodimension, Eigen::Index integratedChartDimensions,
    double quadratureWeight, double logCoareaJacobian)
{
    ConstrainedQuantumBandBranch result{action,
                                        fluctuations,
                                        physicalCodimension,
                                        integratedChartDimensions,
                                        quadratureWeight,
                                        logCoareaJacobian};
    constrained_quantum_band_detail::validateShape(result);
    return result;
}

// This branch retains every constrained coordinate as a physical observable.
// The caller supplies the actual restricted action kernel for the same plane.
inline ConstrainedQuantumBandBranch affineConstrainedQuantumBandBranch(
    double action, const gaussian::TwistedRestrictedResult& fluctuations,
    const Eigen::MatrixXd& constraintGradients, double quadratureWeight = 1.)
{
    if (constrained_quantum_band_detail::fullDimension(fluctuations) !=
            constraintGradients.rows() ||
        fluctuations.codimension != constraintGradients.cols())
        throw std::invalid_argument(
            "Affine constraints must match the actual restricted band");
    return constrainedQuantumBandBranch(
        action, fluctuations, fluctuations.codimension, 0, quadratureWeight,
        affineQuantumBandLogCoarea(constraintGradients));
}

inline ConstrainedQuantumBandBranch affineConstrainedQuantumBandBranch(
    double action, const gaussian::TwistedRestrictedResult& fluctuations,
    const Eigen::VectorXd& constraintGradient, double quadratureWeight = 1.)
{
    const Eigen::MatrixXd columns = constraintGradient;
    return affineConstrainedQuantumBandBranch(action, fluctuations, columns,
                                              quadratureWeight);
}

// The action and restricted kernel describe the same finite imaginary-time
// measure, with period beta*hbar. A stationary mean, physical curvature,
// branch coverage and integrated chart coarea are caller-owned evidence.
// This positive weight contains no unstable-mode continuation or rate factor.
inline double logConstrainedQuantumBandWeight(
    const std::vector<ConstrainedQuantumBandBranch>& branches, double beta,
    double hbar)
{
    if (branches.empty() || !(beta > 0.) || !std::isfinite(beta) ||
        !(hbar > 0.) || !std::isfinite(hbar))
        throw std::invalid_argument(
            "Nonempty positive band branches and finite positive units "
            "required");
    const double period = beta * hbar;
    if (!(period > 0.) || !std::isfinite(period))
        throw std::invalid_argument(
            "Resolved finite imaginary-time period required");
    const auto dimension = constrained_quantum_band_detail::fullDimension(
        branches.front().fluctuations);
    const auto physical = branches.front().physicalCodimension;
    std::vector<double> logarithms;
    logarithms.reserve(branches.size());
    for (const auto& branch: branches) {
        constrained_quantum_band_detail::validateShape(branch);
        const auto& fluctuations = branch.fluctuations;
        if (constrained_quantum_band_detail::fullDimension(fluctuations) !=
                dimension ||
            branch.physicalCodimension != physical ||
            !(fluctuations.duration > 0.) ||
            !std::isfinite(fluctuations.duration) ||
            std::abs(fluctuations.duration - period) >
                128. * std::numeric_limits<double>::epsilon() *
                    std::max(fluctuations.duration, period))
            throw std::invalid_argument(
                "Band branches must share physical dimension, observable "
                "codimension and imaginary-time period");
        const double gaussian = fluctuations.logPositiveDensity(hbar);
        const long double value =
            -static_cast<long double>(branch.action) / hbar + gaussian +
            std::log(branch.quadratureWeight) + branch.logCoareaJacobian;
        const double logarithm = static_cast<double>(value);
        if (!std::isfinite(logarithm))
            throw std::overflow_error(
                "Unrepresentable positive constrained-band logarithm");
        logarithms.push_back(logarithm);
    }
    const double maximum =
        *std::max_element(logarithms.begin(), logarithms.end());
    long double sum = 0.;
    for (const double value: logarithms)
        sum += std::exp(static_cast<long double>(value) - maximum);
    const double result = maximum + static_cast<double>(std::log(sum));
    if (!std::isfinite(result))
        throw std::overflow_error(
            "Unrepresentable positive constrained-band sum");
    return result;
}

// Both logarithms use the same observable measure and finite-band action.
// Beta is an inverse energy; the returned difference has that energy unit.
inline double constrainedQuantumBandFreeEnergyDifference(
    double logWeight, double referenceLogWeight, double beta)
{
    if (!std::isfinite(logWeight) || !std::isfinite(referenceLogWeight) ||
        !(beta > 0.) || !std::isfinite(beta))
        throw std::invalid_argument(
            "Finite matching band logarithms and positive beta required");
    const double result = static_cast<double>(
        (static_cast<long double>(referenceLogWeight) - logWeight) / beta);
    if (!std::isfinite(result))
        throw std::overflow_error(
            "Unrepresentable constrained-band free energy difference");
    return result;
}
}  // namespace gpr::quantum
