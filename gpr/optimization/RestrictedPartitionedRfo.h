// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace gpr::optim {

struct RestrictedPartitionedRfoStep {
  bool valid = false;
  /// A radius restriction or a homogeneous hard-case boundary is used.
  bool boundary = false;
  bool hard_case = false;
  /// c = sqrt(alpha); finite-alpha stationarity applies to regular steps.
  double scaling = 1.0;
  Eigen::VectorXd eigen_step;
  Eigen::VectorXd cartesian_step;
};

/// Restricted partitioned RFO on an ascending orthonormal Hessian spectrum.
/// Mode zero is maximized and its complement is minimized. The full-column-
/// rank map cartesian_modes converts eigenbasis coefficients to Cartesian
/// displacement; its columns need not be orthonormal. Both partitions share
/// alpha = c^2, with c >= 1, and the Cartesian norm supplies the restriction.
///
/// Regular steps satisfy (D - mu I) s = -g and mu = c^2 g.s in each
/// partition. A feasible pure step has c = 1. A binding step retains the
/// feasible side of a continuous secular branch until the c bracket reaches
/// floating-point resolution; no monotonicity of the Cartesian norm is
/// required. An exact homogeneous hard case retains a boundary direction,
/// rather than claiming a finite alpha resolves a vanishing affine coordinate.
inline RestrictedPartitionedRfoStep restrictedPartitionedRfoStep(
    const Eigen::VectorXd &curvatures, const Eigen::VectorXd &gradient,
    const Eigen::MatrixXd &cartesian_modes, double radius) {
  RestrictedPartitionedRfoStep out;
  const Eigen::Index n = curvatures.size();
  if (n < 2 || gradient.size() != n || cartesian_modes.cols() != n ||
      cartesian_modes.rows() == 0 || !curvatures.allFinite() ||
      !gradient.allFinite() || !cartesian_modes.allFinite() ||
      !(radius > 0.0) || !std::isfinite(radius))
    return out;
  for (Eigen::Index k = 1; k < n; ++k)
    if (curvatures(k) < curvatures(k - 1))
      return out;

  const auto boundary_step = [&](Eigen::VectorXd direction) {
    RestrictedPartitionedRfoStep result;
    Eigen::VectorXd cartesian = cartesian_modes * direction;
    double length = cartesian.stableNorm();
    if (!(length > 0.0) || !std::isfinite(length) || !cartesian.allFinite())
      return result;
    direction *= radius / length;
    if (!direction.allFinite())
      return result;
    cartesian = cartesian_modes * direction;
    length = cartesian.stableNorm();
    // Reconstruction is checked in the physical metric. A downward
    // rounding of the radial factor keeps a boundary point feasible.
    while (length > radius && std::isfinite(length)) {
      const double factor = std::nextafter(radius / length, 0.0);
      if (!(factor > 0.0 && factor < 1.0))
        return result;
      const Eigen::VectorXd smaller = direction * factor;
      if ((smaller.array() == direction.array()).all())
        return result;
      direction = smaller;
      cartesian = cartesian_modes * direction;
      length = cartesian.stableNorm();
    }
    if (!(length > 0.0 && length <= radius) || !direction.allFinite() ||
        !cartesian.allFinite())
      return result;
    result.valid = true;
    result.boundary = true;
    result.hard_case = true;
    result.eigen_step = std::move(direction);
    result.cartesian_step = std::move(cartesian);
    return result;
  };

  // A nonnegative maximized mode with zero gradient has no preferred
  // affine displacement. Its canonical boundary direction also covers
  // a flat selected mode without inventing a nonzero gradient.
  if (gradient(0) == 0.0 && curvatures(0) >= 0.0)
    return boundary_step(Eigen::VectorXd::Unit(n, 0));

  struct Evaluation {
    bool valid = false;
    bool hard_case = false;
    double length = std::numeric_limits<double>::infinity();
    Eigen::VectorXd eigen_step;
    Eigen::VectorXd cartesian_step;
    Eigen::VectorXd hard_direction;
  };

  const auto evaluate = [&](double c) {
    Evaluation value;
    if (!(c >= 1.0) || !std::isfinite(c))
      return value;

    // Dividing the augmented Hessian by c preserves its eigenvectors
    // and avoids forming c*g. A common positive normalization bounds
    // its entries without changing either partition's projective step.
    const Eigen::VectorXd diagonal = curvatures.tail(n - 1) / c;
    const double scale = std::max(diagonal.cwiseAbs().maxCoeff(),
                                  gradient.tail(n - 1).cwiseAbs().maxCoeff());
    Eigen::VectorXd downhill;
    if (gradient.tail(n - 1).isZero(0.0) && curvatures(1) >= 0.0) {
      downhill = Eigen::VectorXd::Zero(n);
      downhill(n - 1) = 1.0;
    } else if (scale == 0.0) {
      downhill = Eigen::VectorXd::Zero(n);
      downhill(0) = 1.0;
    } else {
      Eigen::MatrixXd augmented = Eigen::MatrixXd::Zero(n, n);
      augmented.diagonal().head(n - 1) = diagonal / scale;
      augmented.col(n - 1).head(n - 1) = gradient.tail(n - 1) / scale;
      augmented.row(n - 1).head(n - 1) =
          (gradient.tail(n - 1) / scale).transpose();
      const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(augmented);
      if (spectrum.info() != Eigen::Success)
        return value;
      downhill = spectrum.eigenvectors().col(0);
    }
    if (!downhill.allFinite())
      return value;
    if (downhill(n - 1) < 0.0)
      downhill = -downhill;
    const double tail = downhill(n - 1);
    if (tail == 0.0) {
      value.valid = true;
      bool exact_hard_case = curvatures(1) < 0.0;
      for (Eigen::Index k = 1; k < n && curvatures(k) == curvatures(1); ++k)
        if (gradient(k) != 0.0)
          exact_hard_case = false;
      if (exact_hard_case) {
        value.hard_case = true;
        value.hard_direction = Eigen::VectorXd::Zero(n);
        value.hard_direction.tail(n - 1) = downhill.head(n - 1);
      }
      // Nonzero coupling to the lowest diagonal eigenspace makes
      // this an unresolved affine coordinate, not an exact hard case.
      return value;
    }

    double up_head = 0.0;
    double up_tail = 1.0;
    if (gradient(0) != 0.0) {
      const double b = curvatures(0) / c;
      const double up_scale = std::max(std::abs(b), std::abs(gradient(0)));
      const double half_b = 0.5 * (b / up_scale);
      const double g = gradient(0) / up_scale;
      const double root = std::hypot(half_b, g);
      if (curvatures(0) < 0.0) {
        up_head = g;
        up_tail = -half_b + root;
      } else {
        up_head = half_b + root;
        up_tail = g;
      }
      const double up_norm = std::max(std::abs(up_head), std::abs(up_tail));
      up_head /= up_norm;
      up_tail /= up_norm;
      if (up_tail < 0.0) {
        up_head = -up_head;
        up_tail = -up_tail;
      }
    }
    if (up_tail == 0.0) {
      value.valid = true;
      return value;
    }
    value.eigen_step.resize(n);
    value.eigen_step(0) = up_head / (c * up_tail);
    value.eigen_step.tail(n - 1) = downhill.head(n - 1) / (c * tail);
    value.valid = true;
    // An unrepresentable affine step cannot supply a finite stored
    // candidate; larger c is still tried.
    if (!value.eigen_step.allFinite())
      return value;
    value.cartesian_step = cartesian_modes * value.eigen_step;
    if (!value.cartesian_step.allFinite())
      return value;
    value.length = value.cartesian_step.stableNorm();
    return value;
  };

  Evaluation candidate = evaluate(1.0);
  if (!candidate.valid)
    return out;
  if (candidate.hard_case)
    return boundary_step(candidate.hard_direction);
  if (candidate.length <= radius) {
    if (!(candidate.length > 0.0))
      return out;
    out.valid = true;
    out.eigen_step = std::move(candidate.eigen_step);
    out.cartesian_step = std::move(candidate.cartesian_step);
    return out;
  }

  double lower = 1.0;
  double upper = 1.0;
  Evaluation feasible;
  for (;;) {
    const double largest = std::numeric_limits<double>::max();
    const double next = upper > largest / 2.0 ? largest : 2.0 * upper;
    if (!(next > upper))
      return out;
    upper = next;
    candidate = evaluate(upper);
    if (!candidate.valid)
      return out;
    if (candidate.hard_case)
      return boundary_step(candidate.hard_direction);
    if (candidate.length <= radius) {
      feasible = std::move(candidate);
      break;
    }
    lower = upper;
  }
  for (;;) {
    const double middle = lower + 0.5 * (upper - lower);
    if (!(middle > lower && middle < upper))
      break;
    candidate = evaluate(middle);
    if (!candidate.valid)
      return out;
    if (candidate.hard_case)
      return boundary_step(candidate.hard_direction);
    if (candidate.length <= radius) {
      upper = middle;
      feasible = std::move(candidate);
    } else {
      lower = middle;
    }
  }
  if (!(feasible.length > 0.0 && feasible.length <= radius) ||
      !feasible.eigen_step.allFinite() || !feasible.cartesian_step.allFinite())
    return out;
  out.valid = true;
  out.boundary = true;
  out.scaling = upper;
  out.eigen_step = std::move(feasible.eigen_step);
  out.cartesian_step = std::move(feasible.cartesian_step);
  return out;
}

} // namespace gpr::optim
