// SPDX-License-Identifier: MIT
#pragma once

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <vector>
#include "gpr/quantum/GaussianTwistedRestriction.h"
#include "gpr/quantum/GaussianTwistedTrace.h"

namespace gpr::quantum {
struct ReducedGaussianGLEResult {
  Eigen::MatrixXd effectiveHessian;
  double bathLogAbsDeterminant{};
  double effectiveLogAbsDeterminant{};
  double fullLogAbsDeterminant{};
  Eigen::Index bathNegative{};
  Eigen::Index effectiveNegative{};
  Eigen::Index fullNegative{};
  Eigen::Index bathUnresolved{};
  Eigen::Index effectiveUnresolved{};
  Eigen::Index fullUnresolved{};
};

// Eliminates a positive harmonic environment from a periodic, mass-weighted
// finite-bead action. activeHessians[j] is the statically relaxed active
// curvature A_j in V_ad(x) + 1/2 (y-E^-1 C^T x)^T E (y-E^-1 C^T x).
// The returned active Hessian includes the exact discrete Matsubara memory
// kernel; its determinant combines with the bath determinant to equal the
// determinant of the unreduced full-coordinate action.
inline ReducedGaussianGLEResult reducePeriodicGaussianGLE(
    const std::vector<Eigen::MatrixXd>& activeHessians,
    const Eigen::MatrixXd& coupling,
    const Eigen::MatrixXd& bathCurvature,
    double step,
    double unresolvedTolerance = 1e-12) {
  using Matrix = Eigen::MatrixXd;
  const Eigen::Index beads = static_cast<Eigen::Index>(activeHessians.size());
  const Eigen::Index active = coupling.rows(), bath = coupling.cols();
  auto symmetric = [](const Matrix& matrix) {
    return (matrix - matrix.transpose()).norm() <=
        1e-12 * std::max(1., matrix.norm());
  };
  if (beads < 3 || active <= 0 || bath <= 0 ||
      bathCurvature.rows() != bath || bathCurvature.cols() != bath ||
      !coupling.allFinite() || !bathCurvature.allFinite() ||
      !symmetric(bathCurvature) || !(step > 0.) || !std::isfinite(step) ||
      !(unresolvedTolerance >= 0.) || !std::isfinite(unresolvedTolerance))
    throw std::invalid_argument("Finite periodic action, coupling and symmetric bath required");
  for (const auto& hessian : activeHessians)
    if (hessian.rows() != active || hessian.cols() != active ||
        !hessian.allFinite() || !symmetric(hessian))
      throw std::invalid_argument("Matching finite symmetric active Hessians required");

  Eigen::SelfAdjointEigenSolver<Matrix> bathEigen(bathCurvature);
  if (bathEigen.info() != Eigen::Success ||
      bathEigen.eigenvalues().minCoeff() <= 0.)
    throw std::invalid_argument("The eliminated GLE bath must be positive");
  const auto& frequencies = bathEigen.eigenvalues();
  const Matrix modalCoupling = coupling * bathEigen.eigenvectors();
  std::vector<Matrix> memory;
  memory.reserve(static_cast<std::size_t>(beads));
  for (Eigen::Index mode = 0; mode < beads; ++mode) {
    const double sine = std::sin(std::acos(-1.) * mode / beads);
    const double lambda = 4. * sine * sine / (step * step);
    Eigen::VectorXd weights(bath);
    for (Eigen::Index k = 0; k < bath; ++k)
      weights[k] = lambda / (frequencies[k] * (frequencies[k] + lambda));
    memory.push_back(modalCoupling * weights.asDiagonal() * modalCoupling.transpose());
  }

  const Eigen::Index dimension = beads * active;
  Matrix effective = Matrix::Zero(dimension, dimension);
  for (Eigen::Index i = 0; i < beads; ++i) {
    for (Eigen::Index j = 0; j < beads; ++j) {
      const Eigen::Index separation = (j - i + beads) % beads;
      Matrix kernel = Matrix::Zero(active, active);
      for (Eigen::Index mode = 0; mode < beads; ++mode)
        kernel.noalias() += std::cos(2. * std::acos(-1.) * mode * separation / beads) * memory[mode];
      kernel /= static_cast<double>(beads);
      effective.block(i * active, j * active, active, active) = step * kernel;
      if (i == j) effective.block(i * active, j * active, active, active) += step * activeHessians[i];
      if (i == j) effective.block(i * active, j * active, active, active).diagonal().array() += 2. / step;
      if (j == (i + 1) % beads || i == (j + 1) % beads)
        effective.block(i * active, j * active, active, active).diagonal().array() -= 1. / step;
    }
  }

  const auto inertiaAndLogAbs = [unresolvedTolerance](const Matrix& matrix) {
    Eigen::SelfAdjointEigenSolver<Matrix> eigen(matrix, Eigen::EigenvaluesOnly);
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
      throw std::runtime_error("Periodic Gaussian GLE eigensolve failed");
    Eigen::Index negative = 0, unresolved = 0;
    double logAbs = 0.;
    const double scale = std::max(1., eigen.eigenvalues().cwiseAbs().maxCoeff());
    for (double value : eigen.eigenvalues()) {
      if (std::abs(value) <= unresolvedTolerance * scale) {
        ++unresolved;
      } else {
        negative += value < 0.;
        logAbs += std::log(std::abs(value));
      }
    }
    return std::tuple<double, Eigen::Index, Eigen::Index>{logAbs, negative, unresolved};
  };

  double bathLogAbs = 0.;
  Eigen::Index bathNegative = 0, bathUnresolved = 0;
  for (Eigen::Index mode = 0; mode < beads; ++mode) {
    const double sine = std::sin(std::acos(-1.) * mode / beads);
    const double lambda = 4. * sine * sine / (step * step);
    for (Eigen::Index k = 0; k < bath; ++k) {
      const double value = step * (frequencies[k] + lambda);
      if (std::abs(value) <= unresolvedTolerance) ++bathUnresolved;
      else {
        bathNegative += value < 0.;
        bathLogAbs += std::log(std::abs(value));
      }
    }
  }
  const auto [effectiveLogAbs, effectiveNegative, effectiveUnresolved] = inertiaAndLogAbs(effective);
  const Eigen::Index fullNegative = bathNegative + effectiveNegative;
  const Eigen::Index fullUnresolved = bathUnresolved + effectiveUnresolved;
  return {std::move(effective), bathLogAbs, effectiveLogAbs,
          bathLogAbs + effectiveLogAbs, bathNegative, effectiveNegative,
          fullNegative, bathUnresolved, effectiveUnresolved, fullUnresolved};
}

// Builds the active reactant trace used in a saddle-family rate ratio. The
// eliminated-bath determinant is reported by the reduction result and cancels
// only when the same E and C define the saddle and reactant integrations.
inline gaussian::TwistedTraceResult reducedGaussianGLETrace(
    const ReducedGaussianGLEResult& reduced, double duration,
    double unresolvedTolerance = 1e-12) {
  const Eigen::Index dimension = reduced.effectiveHessian.rows();
  if (dimension <= 0 || reduced.effectiveHessian.cols() != dimension ||
      !(duration > 0.) || !std::isfinite(duration) ||
      !(unresolvedTolerance >= 0.) || !std::isfinite(unresolvedTolerance))
    throw std::invalid_argument("Finite reduced Gaussian trace and duration required");
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(
      reduced.effectiveHessian, Eigen::EigenvaluesOnly);
  if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
    throw std::runtime_error("Reduced Gaussian trace eigensolve failed");
  gaussian::TwistedTraceResult trace;
  trace.dimension = dimension;
  trace.duration = duration;
  for (double value : eigen.eigenvalues()) {
    if (std::abs(value) <= unresolvedTolerance *
            std::max(1., eigen.eigenvalues().cwiseAbs().maxCoeff())) {
      ++trace.unresolvedSchurEigenvalues;
      ++trace.inertia.zero;
    } else {
      if (value > 0.) ++trace.inertia.positive;
      else ++trace.inertia.negative;
    }
  }
  if (!trace.unresolvedSchurEigenvalues && !trace.inertia.negative)
    trace.logAbsNormalizedDet = reduced.effectiveLogAbsDeterminant;
  return trace;
}

// Restricts the reduced active ring Hessian to the supplied unit phase plane.
// The phase normal must lie entirely in the retained active coordinates so
// its coarea Jacobian is unchanged by bath integration.
inline gaussian::TwistedRestrictedResult reducedGaussianGLERestrictedTrace(
    const ReducedGaussianGLEResult& reduced,
    const Eigen::VectorXd& phaseNormal,
    double duration,
    double unresolvedTolerance = 1e-12) {
  const Eigen::Index fullDimension = reduced.effectiveHessian.rows();
  if (fullDimension < 2 || reduced.effectiveHessian.cols() != fullDimension ||
      phaseNormal.size() != fullDimension || !phaseNormal.allFinite() ||
      std::abs(phaseNormal.squaredNorm()-1.) > 1e-12 ||
      !(duration > 0.) || !std::isfinite(duration) ||
      !(unresolvedTolerance >= 0.) || !std::isfinite(unresolvedTolerance))
    throw std::invalid_argument("Finite reduced Gaussian ring and unit phase normal required");
  Eigen::HouseholderQR<Eigen::MatrixXd> qr(phaseNormal);
  Eigen::MatrixXd orthogonal = qr.householderQ() *
      Eigen::MatrixXd::Identity(fullDimension, fullDimension);
  const Eigen::MatrixXd tangent = orthogonal.rightCols(fullDimension-1);
  const Eigen::MatrixXd restricted = tangent.transpose() *
      reduced.effectiveHessian * tangent;
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(
      restricted, Eigen::EigenvaluesOnly);
  if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
    throw std::runtime_error("Reduced restricted Gaussian eigensolve failed");
  gaussian::TwistedRestrictedResult trace;
  trace.dimension = fullDimension-1;
  trace.codimension = 1;
  trace.duration = duration;
  double logAbs = 0.;
  const double scale = std::max(1., eigen.eigenvalues().cwiseAbs().maxCoeff());
  for (double value : eigen.eigenvalues()) {
    if (std::abs(value) <= unresolvedTolerance*scale) {
      ++trace.unresolvedBorderEigenvalues;
    } else {
      if (value > 0.) ++trace.inertia.positive;
      else ++trace.inertia.negative;
      logAbs += std::log(std::abs(value));
    }
  }
  if (!trace.unresolvedBorderEigenvalues) trace.logAbsNormalizedDet = logAbs;
  return trace;
}
} // namespace gpr::quantum
