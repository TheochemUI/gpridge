// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "NEBPath.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "ClimbingBarrier.h"
#include "RgsaddleClient.h"
#include "gpr/auxiliary/ForceNorm.h"
#include "gpr/auxiliary/IRAAlign.h"
#include "gpr/auxiliary/MinImage.h"
#include "gpr/dimer/Dimer.h"
#include "gpr/ml/UncertaintyAwareSaddle.h"

namespace gpr {
namespace neb {

double saddleForceMagnitude(const Eigen::VectorXd& gradient)
{
    const auto norm = gradient.size() % 3 == 0
                          ? ConvergenceNormType::MAX_FORCE_ON_ATOM
                          : ConvergenceNormType::L2_NORM;
    return gpr::forceNorm(gradient, norm);
}

namespace {

struct InverseDistanceSystem {
    int n_atoms = 0;
    Eigen::Index dof = 0;
    std::vector<std::pair<int, int>> pairs;
    std::vector<Eigen::Index> active_columns;
    const gpr::geometry::PairBox* box = nullptr;

    [[nodiscard]] Eigen::Vector3d pairVector(const Eigen::VectorXd& x, int a,
                                             int b) const
    {
        const Eigen::Vector3d Ra = x.segment<3>(3 * a);
        const Eigen::Vector3d Rb = x.segment<3>(3 * b);
        if (box == nullptr || !box->periodic()) return Rb - Ra;
        return box->displacement(Ra, Rb);
    }

    [[nodiscard]] Eigen::VectorXd values(const Eigen::VectorXd& x) const
    {
        Eigen::VectorXd q(static_cast<Eigen::Index>(pairs.size()));
        for (Eigen::Index row = 0;
             row < static_cast<Eigen::Index>(pairs.size()); ++row) {
            const auto& pair = pairs[static_cast<std::size_t>(row)];
            const Eigen::Vector3d d = pairVector(x, pair.first, pair.second);
            // Numerical floor (not a physical parameter): keep 1/r finite for a
            // near-coincident pair so the retraction can pull the collision
            // back instead of aborting. A huge 1/r still signals the collapse
            // to the Newton solve. Throwing here defeated the retraction's
            // purpose and crashed Baker 05/23 whose bands transiently bring a
            // pair to ~0.
            const double r = std::max(d.norm(), 1.0e-10);
            q(row) = 1.0 / r;
        }
        return q;
    }

    [[nodiscard]] Eigen::MatrixXd jacobianActive(const Eigen::VectorXd& x) const
    {
        Eigen::MatrixXd Jfull =
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(pairs.size()), dof);
        for (Eigen::Index row = 0;
             row < static_cast<Eigen::Index>(pairs.size()); ++row) {
            const auto& pair = pairs[static_cast<std::size_t>(row)];
            const int a = pair.first;
            const int b = pair.second;
            const Eigen::Vector3d d = pairVector(x, a, b);
            // Numerical floor (see values()): keep 1/r^3 finite for a
            // near-coincident pair so the retraction Jacobian stays defined.
            const double r2 = std::max(d.squaredNorm(), 1.0e-20);
            const double inv_r3 = 1.0 / (r2 * std::sqrt(r2));
            const Eigen::Vector3d grad_a = inv_r3 * d;
            Jfull.block<1, 3>(row, 3 * a) = grad_a.transpose();
            Jfull.block<1, 3>(row, 3 * b) = -grad_a.transpose();
        }

        Eigen::MatrixXd J(Jfull.rows(),
                          static_cast<Eigen::Index>(active_columns.size()));
        for (Eigen::Index col = 0;
             col < static_cast<Eigen::Index>(active_columns.size()); ++col) {
            J.col(col) =
                Jfull.col(active_columns[static_cast<std::size_t>(col)]);
        }
        return J;
    }
};

InverseDistanceSystem makeInverseDistanceSystem(
    int n_atoms, Eigen::Index dof, const std::vector<char>& moving_atoms,
    const gpr::geometry::PairBox* box)
{
    if (n_atoms < 2) {
        throw std::invalid_argument(
            "NEBPath inverse-distance geodesic requires at least two atoms");
    }
    if (dof != static_cast<Eigen::Index>(3 * n_atoms)) {
        throw std::invalid_argument(
            "NEBPath inverse-distance geodesic atom count does not match "
            "coordinates");
    }
    if (!moving_atoms.empty() &&
        static_cast<int>(moving_atoms.size()) != n_atoms) {
        throw std::invalid_argument(
            "NEBPath inverse-distance moving-atom mask size mismatch");
    }

    InverseDistanceSystem system;
    system.n_atoms = n_atoms;
    system.dof = dof;
    system.box = box;
    system.pairs.reserve(static_cast<std::size_t>(n_atoms * (n_atoms - 1) / 2));
    for (int a = 0; a < n_atoms; ++a) {
        const bool a_active =
            moving_atoms.empty() || moving_atoms[static_cast<std::size_t>(a)];
        if (a_active) {
            for (int c = 0; c < 3; ++c) {
                system.active_columns.push_back(3 * a + c);
            }
        }
        for (int b = a + 1; b < n_atoms; ++b) {
            const bool b_active = moving_atoms.empty() ||
                                  moving_atoms[static_cast<std::size_t>(b)];
            if (a_active || b_active) system.pairs.emplace_back(a, b);
        }
    }
    if (system.pairs.empty() || system.active_columns.empty()) {
        throw std::invalid_argument(
            "NEBPath inverse-distance geodesic has no active atom pairs");
    }
    return system;
}

Eigen::VectorXd solveInverseDistanceTarget(const InverseDistanceSystem& system,
                                           const Eigen::VectorXd& start,
                                           const Eigen::VectorXd& target)
{
    Eigen::VectorXd x = start;
    Eigen::VectorXd best = x;
    const double target_scale = std::max(1.0, target.norm());
    const double residual_tol =
        std::numeric_limits<double>::epsilon() * target_scale *
        std::max<double>(
            1.0,
            static_cast<double>(target.size() + system.active_columns.size()));
    double best_residual = (system.values(x) - target).norm();
    if (best_residual <= residual_tol) return best;

    const int max_newton_steps =
        std::max<int>(1, static_cast<int>(system.active_columns.size()));
    for (int iter = 0; iter < max_newton_steps; ++iter) {
        const Eigen::VectorXd q = system.values(x);
        const Eigen::VectorXd residual = target - q;
        if (residual.norm() <= residual_tol) return x;
        const Eigen::MatrixXd J = system.jacobianActive(x);
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(
            J, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const Eigen::VectorXd singular = svd.singularValues();
        if (singular.size() == 0) break;
        const double sigma_max = singular.cwiseAbs().maxCoeff();
        if (!(sigma_max > 0.0) || !std::isfinite(sigma_max)) break;
        const double sv_cutoff =
            std::numeric_limits<double>::epsilon() *
            static_cast<double>(std::max(J.rows(), J.cols())) * sigma_max;
        Eigen::VectorXd scaled = svd.matrixU().transpose() * residual;
        for (Eigen::Index i = 0; i < singular.size(); ++i) {
            scaled(i) =
                (singular(i) > sv_cutoff) ? scaled(i) / singular(i) : 0.0;
        }
        const Eigen::VectorXd delta_active = svd.matrixV() * scaled;
        if (delta_active.size() !=
                static_cast<Eigen::Index>(system.active_columns.size()) ||
            !delta_active.allFinite() || delta_active.norm() == 0.0) {
            break;
        }

        bool accepted = false;
        double alpha = 1.0;
        for (int ls = 0; ls < std::numeric_limits<double>::digits; ++ls) {
            Eigen::VectorXd trial = x;
            for (Eigen::Index col = 0; col < delta_active.size(); ++col) {
                trial(system.active_columns[static_cast<std::size_t>(col)]) +=
                    alpha * delta_active(col);
            }
            if (!trial.allFinite()) {
                alpha *= 0.5;
                continue;
            }
            const double trial_residual =
                (system.values(trial) - target).norm();
            if (std::isfinite(trial_residual) &&
                trial_residual < best_residual) {
                x = trial;
                best = trial;
                best_residual = trial_residual;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted || best_residual <= residual_tol) break;
    }
    return best;
}

double spacingDeviationFromCumulativeArc(const std::vector<double>& s,
                                         int anchor_index)
{
    const int N = static_cast<int>(s.size());
    if (N < 3) return 0.0;
    const bool keep_anchor = anchor_index > 0 && anchor_index < N - 1;
    const double L = s[N - 1] - s[0];
    if (L <= std::numeric_limits<double>::min()) return 0.0;
    const double h = L / static_cast<double>(N - 1);
    const double left_length = keep_anchor ? s[anchor_index] - s[0] : 0.0;
    const double right_length = keep_anchor ? s[N - 1] - s[anchor_index] : 0.0;
    const double left_h =
        keep_anchor ? left_length / static_cast<double>(anchor_index) : h;
    const double right_h =
        keep_anchor ? right_length / static_cast<double>(N - 1 - anchor_index)
                    : h;
    double max_dev = 0.0;
    if (keep_anchor) {
        if (left_h > std::numeric_limits<double>::min()) {
            for (int i = 0; i < anchor_index; ++i) {
                max_dev = std::max(
                    max_dev, std::abs((s[i + 1] - s[i]) - left_h) / left_h);
            }
        }
        if (right_h > std::numeric_limits<double>::min()) {
            for (int i = anchor_index; i < N - 1; ++i) {
                max_dev = std::max(
                    max_dev, std::abs((s[i + 1] - s[i]) - right_h) / right_h);
            }
        }
        return max_dev;
    }
    for (int i = 0; i < N - 1; ++i) {
        max_dev = std::max(max_dev, std::abs((s[i + 1] - s[i]) - h) / h);
    }
    return max_dev;
}

double targetArcForImage(const std::vector<double>& s, int image_idx,
                         int anchor_index)
{
    const int N = static_cast<int>(s.size());
    const bool keep_anchor = anchor_index > 0 && anchor_index < N - 1;
    const double L = s[N - 1] - s[0];
    if (!keep_anchor) {
        return s[0] +
               static_cast<double>(image_idx) * L / static_cast<double>(N - 1);
    }
    if (image_idx < anchor_index) {
        const double left_length = s[anchor_index] - s[0];
        return s[0] + static_cast<double>(image_idx) * left_length /
                          static_cast<double>(anchor_index);
    }
    const double right_length = s[N - 1] - s[anchor_index];
    return s[anchor_index] + static_cast<double>(image_idx - anchor_index) *
                                 right_length /
                                 static_cast<double>(N - 1 - anchor_index);
}

// Cumulative rest-length fractions of this arc, renormalised on each side of
// an anchor so the anchor stays put. Empty when the lengths cannot be used.
std::vector<double> restLengthSegmentTargets(
    const std::vector<double>& s, const std::vector<double>& rest_lengths,
    int anchor_index)
{
    const int N = static_cast<int>(s.size());
    if (N < 2 || static_cast<int>(rest_lengths.size()) != N - 1) return {};
    double total = 0.0;
    for (double rest: rest_lengths)
        total += rest;
    if (!(total > 0.0) || !std::isfinite(total)) return {};

    std::vector<double> fraction(static_cast<std::size_t>(N), 0.0);
    for (int i = 1; i < N; ++i) {
        fraction[static_cast<std::size_t>(i)] =
            fraction[static_cast<std::size_t>(i - 1)] +
            rest_lengths[static_cast<std::size_t>(i - 1)] / total;
    }
    fraction[static_cast<std::size_t>(N - 1)] = 1.0;

    const bool keep_anchor = anchor_index > 0 && anchor_index < N - 1;
    const double arc_length = s[static_cast<std::size_t>(N - 1)] - s[0];
    std::vector<double> target(static_cast<std::size_t>(N - 1), 0.0);
    if (!keep_anchor) {
        for (int i = 0; i < N - 1; ++i) {
            const double piece = fraction[static_cast<std::size_t>(i + 1)] -
                                 fraction[static_cast<std::size_t>(i)];
            target[static_cast<std::size_t>(i)] = piece * arc_length;
        }
        return target;
    }

    const double left_length = s[static_cast<std::size_t>(anchor_index)] - s[0];
    const double right_length = s[static_cast<std::size_t>(N - 1)] -
                                s[static_cast<std::size_t>(anchor_index)];
    const double anchor_fraction =
        fraction[static_cast<std::size_t>(anchor_index)];
    for (int i = 0; i < N - 1; ++i) {
        const double piece = fraction[static_cast<std::size_t>(i + 1)] -
                             fraction[static_cast<std::size_t>(i)];
        const double current =
            s[static_cast<std::size_t>(i + 1)] - s[static_cast<std::size_t>(i)];
        if (i < anchor_index) {
            target[static_cast<std::size_t>(i)] =
                (anchor_fraction > 0.0) ? piece / anchor_fraction * left_length
                                        : current;
        } else {
            target[static_cast<std::size_t>(i)] =
                (anchor_fraction < 1.0)
                    ? piece / (1.0 - anchor_fraction) * right_length
                    : current;
        }
    }
    return target;
}

double deviationFromSegmentTargets(const std::vector<double>& s,
                                   const std::vector<double>& target)
{
    double max_dev = 0.0;
    for (int i = 0; i < static_cast<int>(target.size()); ++i) {
        const double length_target = target[static_cast<std::size_t>(i)];
        if (length_target <= std::numeric_limits<double>::min()) continue;
        const double length =
            s[static_cast<std::size_t>(i + 1)] - s[static_cast<std::size_t>(i)];
        max_dev =
            std::max(max_dev, std::abs(length - length_target) / length_target);
    }
    return max_dev;
}

double cumulativeTargetArc(const std::vector<double>& s,
                           const std::vector<double>& target, int image_idx)
{
    double arc = s[0];
    for (int i = 0; i < image_idx; ++i)
        arc += target[static_cast<std::size_t>(i)];
    return arc;
}

// Empty coordinates keep the full chord. A set is the weighted spring
// length; the caller removes a free crystal's net translation first.
double springArcLength(const Eigen::VectorXd& delta,
                       const std::vector<Eigen::Index>& coordinates,
                       const std::vector<double>& weights)
{
    if (coordinates.empty()) return delta.norm();
    double sum = 0.0;
    for (std::size_t n = 0; n < coordinates.size(); ++n) {
        const double component = delta(coordinates[n]);
        const double weight = weights.empty() ? 1.0 : weights[n];
        sum += weight * component * component;
    }
    return std::sqrt(sum);
}

// A zero mask entry is not a degree of freedom. An empty mask writes
// nothing, and a coordinate that already matches the reference stays.
void holdFixedAtoms(Eigen::Ref<Eigen::VectorXd> positions,
                    const std::vector<char>& moving_atoms,
                    const Eigen::VectorXd& reference)
{
    if (moving_atoms.empty() || positions.size() != reference.size() ||
        positions.size() != static_cast<Eigen::Index>(moving_atoms.size() * 3))
        return;
    for (int atom = 0; atom < static_cast<int>(moving_atoms.size()); ++atom) {
        if (moving_atoms[static_cast<std::size_t>(atom)]) continue;
        positions.segment<3>(3 * atom) = reference.segment<3>(3 * atom);
    }
}

void clearFixedComponents(Eigen::Ref<Eigen::VectorXd> delta,
                          const std::vector<char>& moving_atoms)
{
    if (moving_atoms.empty() ||
        delta.size() != static_cast<Eigen::Index>(moving_atoms.size() * 3))
        return;
    for (int atom = 0; atom < static_cast<int>(moving_atoms.size()); ++atom) {
        if (moving_atoms[static_cast<std::size_t>(atom)]) continue;
        delta.segment<3>(3 * atom).setZero();
    }
}

}  // namespace

NEBPath::NEBPath(const Eigen::VectorXd& initial,
                 const Eigen::VectorXd& final_state, int n_images,
                 double spring_constant)
    : spring_constant_(spring_constant)
{
    int total = n_images + 2;  // including endpoints
    images_.resize(total);
    neb_forces_.resize(total);

    // Endpoint images
    images_[0].positions = initial;
    images_[0].gradient = Eigen::VectorXd::Zero(initial.size());
    images_[0].is_endpoint = true;
    images_[total - 1].positions = final_state;
    images_[total - 1].gradient = Eigen::VectorXd::Zero(final_state.size());
    images_[total - 1].is_endpoint = true;

    // Linear interpolation for intermediate images
    for (int i = 1; i < total - 1; ++i) {
        double t = static_cast<double>(i) / (total - 1);
        images_[i].positions = (1.0 - t) * initial + t * final_state;
        images_[i].gradient.resize(initial.size());
        images_[i].gradient.setZero();
    }

    for (auto& f: neb_forces_) {
        f.resize(initial.size());
        f.setZero();
    }
}

NEBPath::NEBPath(const EigenMatrix& image_positions, double spring_constant)
    : spring_constant_(spring_constant)
{
    if (image_positions.rows() < 2 || image_positions.cols() == 0) {
        throw std::invalid_argument(
            "NEBPath image_positions must contain at least two non-empty rows");
    }

    const int total = static_cast<int>(image_positions.rows());
    const int n_coords = static_cast<int>(image_positions.cols());
    images_.resize(total);
    neb_forces_.resize(total);

    for (int i = 0; i < total; ++i) {
        images_[i].positions = image_positions.row(i).transpose();
        images_[i].gradient = Eigen::VectorXd::Zero(n_coords);
        images_[i].is_endpoint = (i == 0 || i == total - 1);
    }

    for (auto& f: neb_forces_) {
        f = Eigen::VectorXd::Zero(n_coords);
    }
}

void NEBPath::setPeriodicCell(const std::array<double, 9>& cell)
{
    cell_ = cell;
    periodic_ = gpr::geometry::cellIsMicLattice(cell_.data());
    if (periodic_)
        periodic_box_.reset(cell_.data());
    else
        periodic_box_ = gpr::geometry::PairBox();
}

void NEBPath::setMovingAtoms(std::vector<char> moving_atoms)
{
    if (!images_.empty() && !moving_atoms.empty() &&
        static_cast<Eigen::Index>(moving_atoms.size() * 3) !=
            images_[0].positions.size()) {
        throw std::invalid_argument("NEBPath moving-atom mask size mismatch");
    }
    moving_atoms_ = std::move(moving_atoms);
    for (int i = 1; i < numImages() - 1; ++i)
        pinFixedAtoms(images_[i].positions);
}

void NEBPath::setExternalFixedAtoms(bool present)
{
    external_fixed_atoms_ = present;
}

void NEBPath::setSpringCoordinates(std::vector<Eigen::Index> coordinates,
                                   std::vector<double> weights)
{
    const Eigen::Index n_coordinates =
        images_.empty() ? Eigen::Index(0) : images_.front().positions.size();
    if (!weights.empty() && weights.size() != coordinates.size()) {
        throw std::invalid_argument(
            "NEBPath spring weights must match the spring coordinates");
    }
    std::vector<std::pair<Eigen::Index, double>> paired;
    paired.reserve(coordinates.size());
    for (std::size_t i = 0; i < coordinates.size(); ++i) {
        const double weight = weights.empty() ? 1.0 : weights[i];
        if (!std::isfinite(weight) || weight < 0.0) {
            throw std::invalid_argument(
                "NEBPath spring weights must be finite and non-negative");
        }
        paired.emplace_back(coordinates[i], weight);
    }
    std::sort(paired.begin(), paired.end(),
              [](const std::pair<Eigen::Index, double>& a,
                 const std::pair<Eigen::Index, double>& b) {
                  return a.first < b.first;
              });
    for (std::size_t i = 1; i < paired.size(); ++i) {
        if (paired[i].first == paired[i - 1].first) {
            throw std::invalid_argument(
                "NEBPath spring coordinates must be distinct");
        }
    }
    if (!paired.empty() &&
        (paired.front().first < 0 || paired.back().first >= n_coordinates)) {
        throw std::invalid_argument(
            "NEBPath spring coordinates must index the band coordinates");
    }
    spring_coordinates_.resize(paired.size());
    spring_weights_.clear();
    const bool weighted =
        !weights.empty() &&
        std::any_of(paired.begin(), paired.end(),
                    [](const std::pair<Eigen::Index, double>& item) {
                        return item.second != 1.0;
                    });
    if (weighted) spring_weights_.resize(paired.size());
    for (std::size_t i = 0; i < paired.size(); ++i) {
        spring_coordinates_[i] = paired[i].first;
        if (weighted) spring_weights_[i] = paired[i].second;
    }
}

void NEBPath::setMolecularRigidMotion(bool enabled)
{
    molecular_rigid_motion_ = enabled;
}

bool NEBPath::molecularRigidMotion() const
{
    return molecular_rigid_motion_ && !periodic_ && allAtomsFree() &&
           !images_.empty() && images_[0].positions.size() >= 6 &&
           images_[0].positions.size() % 3 == 0;
}

void NEBPath::projectPhysicalVector(const Eigen::VectorXd& reference,
                                    Eigen::Ref<Eigen::VectorXd> vector) const
{
    if (!molecularRigidMotion()) return;
    if (reference.size() != vector.size() || reference.size() % 3 != 0 ||
        !reference.allFinite() || !vector.allFinite())
        throw std::invalid_argument("invalid molecular rigid projection input");
    gpr::Coord coordinates(1, reference.size());
    coordinates.row(0) = reference.transpose();
    const Eigen::MatrixXd basis = dimer::rigid_motion_basis(coordinates);
    const Eigen::VectorXd coefficients = basis.transpose() * vector;
    vector.noalias() -= basis * coefficients;
}

Eigen::VectorXd NEBPath::alignMolecularGeometry(
    const Eigen::VectorXd& reference, const Eigen::VectorXd& geometry) const
{
    if (!molecularRigidMotion()) return geometry;
    if (reference.size() != geometry.size() || reference.size() % 3 != 0 ||
        !reference.allFinite() || !geometry.allFinite())
        throw std::invalid_argument("invalid molecular rigid alignment input");
    if ((reference.array() == geometry.array()).all()) return geometry;
    const Eigen::VectorXd aligned =
        aux::kabschAlignProductToReactant(reference, geometry);
    // Retain exact coordinates when a rigid transform differs only by the
    // roundoff of the centroid and covariance calculations.
    const double resolution =
        std::numeric_limits<double>::epsilon() *
        static_cast<double>(reference.size()) *
        std::max({1.0, reference.norm(), geometry.norm()});
    if ((aligned - reference).norm() <= resolution) return reference;
    if ((aligned - geometry).norm() <= resolution) return geometry;
    return aligned;
}

void NEBPath::alignMolecularFrames()
{
    if (!molecularRigidMotion()) return;
    const Eigen::VectorXd reference = images_[0].positions;
    for (int i = 1; i < numImages(); ++i) {
        const Eigen::VectorXd aligned =
            alignMolecularGeometry(reference, images_[i].positions);
        if ((aligned.array() == images_[i].positions.array()).all()) continue;
        images_[i].positions = aligned;
        invalidateResampledImage(i);
        neb_forces_[i].setZero();
    }
}

void NEBPath::pinFixedAtoms(Eigen::Ref<Eigen::VectorXd> positions) const
{
    if (images_.empty()) return;
    holdFixedAtoms(positions, moving_atoms_, images_[0].positions);
}

void NEBPath::maskFixedForce(Eigen::Ref<Eigen::VectorXd> force) const
{
    clearFixedComponents(force, moving_atoms_);
}

Eigen::VectorXd NEBPath::segmentDisplacement(const Eigen::VectorXd& from,
                                             const Eigen::VectorXd& to) const
{
    if (molecularRigidMotion()) return alignMolecularGeometry(from, to) - from;
    return gpr::geometry::flatMinimumImageDisplacement(
        periodic_ ? &periodic_box_ : nullptr, from, to);
}

bool NEBPath::allAtomsFree() const
{
    return std::all_of(moving_atoms_.begin(), moving_atoms_.end(),
                       [](char moves) { return moves != 0; });
}

void NEBPath::removeNetTranslation(Eigen::VectorXd& delta) const
{
    // A free crystal has three translational zero modes. The minimum-image
    // chord can still carry a net slide; the tangent and the spring live in
    // the translation-free space, matching a band whose projected force has
    // had the same slide removed. Fixed atoms pin the frame, so the slide
    // is then a real displacement and stays; that holds as well for fixed
    // atoms kept outside the band coordinates (a single adatom over a
    // frozen surface), where removing the mean would erase the whole chord.
    if (!periodic_ || external_fixed_atoms_ || !allAtomsFree() ||
        delta.size() % 3 != 0)
        return;
    const int n_atoms = static_cast<int>(delta.size() / 3);
    if (n_atoms == 0) return;
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    for (int atom = 0; atom < n_atoms; ++atom)
        sum += delta.segment<3>(3 * atom);
    const Eigen::Vector3d mean = sum / static_cast<double>(n_atoms);
    for (int atom = 0; atom < n_atoms; ++atom)
        delta.segment<3>(3 * atom) -= mean;
}

void NEBPath::interpolateFromEndpoints()
{
    const int total = numImages();
    if (total < 2) return;
    const Eigen::VectorXd initial = images_[0].positions;
    const Eigen::VectorXd stored_final = images_.back().positions;
    // Interior images already follow this chord. A product atom stored on
    // another lattice image is the same geometry with a long Cartesian
    // jump, which the local residual then treats as a large displacement.
    // Keep the stored coordinate when it already is the minimum image, so
    // an endpoint that did not cross the cell stays bit for bit.
    const Eigen::VectorXd chord = segmentDisplacement(initial, stored_final);
    if (periodic_ && initial.size() == stored_final.size() &&
        initial.size() % 3 == 0) {
        const Eigen::VectorXd unwrapped = initial + chord;
        Eigen::VectorXd final_state = stored_final;
        bool reimaged = false;
        for (Eigen::Index atom = 0; atom < initial.size() / 3; ++atom) {
            if ((unwrapped.segment<3>(3 * atom) -
                 stored_final.segment<3>(3 * atom))
                    .norm() <= 1e-8)
                continue;
            final_state.segment<3>(3 * atom) = unwrapped.segment<3>(3 * atom);
            reimaged = true;
        }
        if (reimaged) {
            images_.back().positions = final_state;
            images_.back().energy = 0.0;
            images_.back().evaluated = false;
            if (images_.back().gradient.size() == final_state.size())
                images_.back().gradient.setZero();
        }
    }
    for (int i = 1; i < total - 1; ++i) {
        const double t = static_cast<double>(i) / (total - 1);
        if (periodic_)
            images_[i].positions = initial + t * chord;
        else
            images_[i].positions = (1.0 - t) * initial + t * stored_final;
        images_[i].gradient = Eigen::VectorXd::Zero(initial.size());
        images_[i].energy = 0.0;
        images_[i].evaluated = false;
        images_[i].is_endpoint = false;
        pinFixedAtoms(images_[i].positions);
    }
}

bool NEBPath::seedFromRuntime(RuntimeSeed kind, int n_atoms,
                              const std::vector<char>& moving_atoms,
                              double alpha)
{
    RgsaddleClient runtime;
    if (!runtime.load() || !runtime.hasPathSeeds()) {
        throw std::runtime_error("rgsaddle path seed: " +
                                 runtime.lastMessage());
    }
    const int n_int = numIntermediate();
    const int64_t n_images = n_int + 2;
    const Eigen::Index dof = 3 * static_cast<Eigen::Index>(n_atoms);
    if (images_[0].positions.size() != dof ||
        images_.back().positions.size() != dof) {
        throw std::invalid_argument(
            "rgsaddle path seed: endpoint size does not match n_atoms");
    }
    // rgsaddle marks the atoms it holds; moving_atoms marks the others.
    std::vector<uint8_t> mask;
    if (!moving_atoms.empty()) {
        if (static_cast<int>(moving_atoms.size()) != n_atoms) {
            throw std::invalid_argument(
                "rgsaddle path seed: moving_atoms size does not match n_atoms");
        }
        mask.resize(moving_atoms.size());
        for (size_t i = 0; i < moving_atoms.size(); ++i) {
            mask[i] = moving_atoms[i] ? 0 : 1;
        }
    }
    const uint8_t* mask_ptr = mask.empty() ? nullptr : mask.data();
    const double* cell = periodic_ ? cell_.data() : nullptr;
    std::vector<double> out(static_cast<size_t>(n_images * dof));
    const double* reactant = images_[0].positions.data();
    const double* product = images_.back().positions.data();
    int status = -1;
    if (kind == RuntimeSeed::Idpp) {
        // Per-image L-BFGS. The former steepest-descent seed used the
        // same iteration cap, force tolerance and step.
        status =
            runtime.idppFixedPath(n_images, n_atoms, reactant, product, cell,
                                  mask_ptr, 200, 0.01, 0.1, out.data());
    } else if (kind == RuntimeSeed::Collective) {
        // No collective C entry. Alternating S-IDPP with the insertion
        // stage skipped (short_iterations 0) relaxes the whole chain.
        status = runtime.sidppAlternatingPath(
            false, n_images, n_atoms, reactant, product, cell, mask_ptr, 0.33,
            0, 500, 0.01, 0.05, spring_constant_, out.data());
    } else {
        // Unit IDPP spring, not the physical NEB spring. Inverse-distance
        // is the --sidpp-geodesic blend, not rgsaddle_geodesic_path.
        status = runtime.sidppAlternatingPath(
            kind == RuntimeSeed::SidppInverseDistance, n_images, n_atoms,
            reactant, product, cell, mask_ptr, alpha, 100, 500, 0.01, 0.05, 1.0,
            out.data());
    }
    if (status != 0) {
        throw std::runtime_error("rgsaddle path seed failed with status " +
                                 std::to_string(status));
    }
    for (int i = 0; i < n_int; ++i) {
        images_[i + 1].positions = Eigen::Map<const Eigen::VectorXd>(
            out.data() + static_cast<size_t>(i + 1) * dof, dof);
    }
    return true;
}

void NEBPath::initializeIDPP(int n_atoms, bool collective)
{
    initializeIDPP(n_atoms, {}, collective);
}

void NEBPath::initializeIDPP(int n_atoms, const std::vector<char>& moving_atoms,
                             bool collective)
{
    int n_int = numIntermediate();
    if (n_int <= 0 || n_atoms <= 0) return;

    seedFromRuntime(collective ? RuntimeSeed::Collective : RuntimeSeed::Idpp,
                    n_atoms, moving_atoms, 0.0);
}

void NEBPath::initializeSIDPP(int n_atoms, double alpha)
{
    initializeSIDPP(n_atoms, {}, alpha);
}

void NEBPath::initializeSIDPP(int n_atoms,
                              const std::vector<char>& moving_atoms,
                              double alpha)
{
    int n_int = numIntermediate();
    if (n_int <= 0 || n_atoms <= 0) return;
    // The IDPP interpolation relaxes on the image-dependent-pair-potential
    // surface, whose spring is in normalized pair-distance units -- NOT the
    // physical NEB spring constant (eV/A). Feeding the NEB k_max (energy-
    // weighted, up to ~9.72) over-stiffens the IDPP relaxation and produces a
    // distorted initial path that drops the band into a higher-saddle basin.
    // Use the standard unit IDPP spring, decoupled from the NEB spring.
    seedFromRuntime(RuntimeSeed::Sidpp, n_atoms, moving_atoms, alpha);
}

void NEBPath::initializeSIDPPGeodesic(int n_atoms, double alpha)
{
    initializeSIDPPGeodesic(n_atoms, {}, alpha);
}

void NEBPath::initializeSIDPPGeodesic(int n_atoms,
                                      const std::vector<char>& moving_atoms,
                                      double alpha)
{
    int n_int = numIntermediate();
    if (n_int <= 0 || n_atoms <= 0) return;
    // Same decoupled unit IDPP spring as initializeSIDPP: the geodesic
    // inverse-distance relaxation runs on the normalized pair-distance
    // surface, so feeding the physical NEB k_max (up to ~9.72) over-stiffens
    // it and distorts the path into a higher-saddle basin.
    seedFromRuntime(RuntimeSeed::SidppInverseDistance, n_atoms, moving_atoms,
                    alpha);
}

bool NEBPath::rawTangent(int i, Eigen::VectorXd& tau, Eigen::VectorXd& tau_plus,
                         double& own_weight) const
{
    // Improved tangent estimate (Henkelman & Jonsson, JCP 113, 2000)
    tau_plus =
        segmentDisplacement(images_[i].positions, images_[i + 1].positions);
    clearFixedComponents(tau_plus, moving_atoms_);
    Eigen::VectorXd tau_minus;
    if (molecularRigidMotion()) {
        tau_minus = -segmentDisplacement(images_[i].positions,
                                         images_[i - 1].positions);
    } else {
        tau_minus =
            segmentDisplacement(images_[i - 1].positions, images_[i].positions);
    }
    clearFixedComponents(tau_minus, moving_atoms_);
    removeNetTranslation(tau_plus);
    removeNetTranslation(tau_minus);
    projectPhysicalVector(images_[i].positions, tau_plus);
    projectPhysicalVector(images_[i].positions, tau_minus);

    double e_i = images_[i].energy;
    double e_plus = images_[i + 1].energy;
    double e_minus = images_[i - 1].energy;

    // A quiet NaN must not reach std::abs: that raises an invalid
    // floating-point exception when traps are on. The explicit branch
    // reports no tangent and does not compare the energies.
    if (!std::isfinite(e_i) || !std::isfinite(e_plus) ||
        !std::isfinite(e_minus)) {
        return false;
    }

    // The image's own position enters the forward chord with weight -1
    // and the backward chord with weight +1; own_weight is their sum under
    // the weights the chords carry in the tangent.
    if (e_plus > e_i && e_i > e_minus) {
        tau = tau_plus;
        own_weight = -1.0;
    } else if (e_plus < e_i && e_i < e_minus) {
        tau = tau_minus;
        own_weight = 1.0;
    } else {
        double dE_max =
            std::max(std::abs(e_plus - e_i), std::abs(e_minus - e_i));
        double dE_min =
            std::min(std::abs(e_plus - e_i), std::abs(e_minus - e_i));

        if (e_plus > e_minus) {
            tau = dE_max * tau_plus + dE_min * tau_minus;
            own_weight = dE_min - dE_max;
        } else {
            tau = dE_min * tau_plus + dE_max * tau_minus;
            own_weight = dE_max - dE_min;
        }
    }
    return true;
}

Eigen::VectorXd NEBPath::tangent(int i) const
{
    if (i <= 0 || i >= numImages() - 1) {
        return Eigen::VectorXd::Zero(images_[0].positions.size());
    }

    Eigen::VectorXd tau, tau_plus;
    double own_weight = 0.0;
    if (!rawTangent(i, tau, tau_plus, own_weight)) {
        return Eigen::VectorXd::Zero(images_[i].positions.size());
    }

    // Zero-norm fallback to tau_plus, matching eOn NEBTangent
    // normalizeTangent. The weighted-average branch can cancel to zero
    // at a strict extremum with symmetric |dE| and anti-parallel
    // position deltas; without the fallback Eigen normalize() produces
    // NaN and poisons F_perp downstream.
    // An infinite norm also fails the unit-vector contract: Inf > 1e-10,
    // and dividing by Inf stores NaNs. Treat it like a vanished tangent.
    double n = tau.norm();
    if (std::isfinite(n) && n > 1e-10) {
        tau /= n;
        return tau;
    }
    Eigen::VectorXd fb = tau_plus;
    if (!fb.allFinite()) {
        return Eigen::VectorXd::Zero(fb.size());
    }
    double nf = fb.norm();
    if (nf > 1e-10) {
        fb /= nf;
    }
    return fb;
}

double NEBPath::tangentStiffness(int i) const
{
    if (i <= 0 || i >= numImages() - 1) return 0.0;
    Eigen::VectorXd tau, tau_plus;
    double own_weight = 0.0;
    if (!rawTangent(i, tau, tau_plus, own_weight)) return 0.0;
    const Eigen::VectorXd& gradient = images_[i].gradient;
    const double length = tau.norm();
    if (!(length > 1e-10) || gradient.size() != tau.size() ||
        !gradient.allFinite())
        return 0.0;
    // d(tau_hat)/dx_i = own_weight / |t| (I - tau_hat tau_hat^T), and the
    // band force holds (g . tau_hat) tau_hat once, or twice on a climbing
    // image.
    const double parallel = gradient.dot(tau) / length;
    const double reflections = images_[i].is_climbing ? 2.0 : 1.0;
    return -reflections * parallel * own_weight / length;
}

void NEBPath::setForceVariance(int i, const Eigen::VectorXd& variance)
{
    if (i < 0 || i >= static_cast<int>(images_.size())) return;
    if (force_variance_.size() != images_.size()) {
        force_variance_.assign(images_.size(), Eigen::VectorXd());
    }
    force_variance_[static_cast<std::size_t>(i)] = variance;
}

void NEBPath::clearForceVariance()
{
    force_variance_.clear();
}

bool NEBPath::hasForceVariance(int i) const
{
    if (i < 0 || static_cast<std::size_t>(i) >= force_variance_.size()) {
        return false;
    }
    const Eigen::VectorXd& v = force_variance_[static_cast<std::size_t>(i)];
    return v.size() > 0 && (v.array() > 0.0).any();
}

void NEBPath::computeNEBForces()
{
    // Energy-weighted variable spring constants. The constant-k
    // formulation lets images bunch together in low-energy basins
    // (the spring contracts equally everywhere; near the saddle the
    // chain is stretched by the climb force without compensating
    // stiffening). With variable k tied to image energy the springs
    // stiffen where the band needs cohesion (around high-energy
    // images, i.e. the saddle region) and slacken in the basins.
    //
    // Per-spring k between adjacent images j-1 and j:
    //   E_pair = max(E_j, E_{j-1})
    //   energy_range = E_max - E_ref
    //   if energy_range < 1e-10 or E_pair <= E_ref:
    //     k_pair = k_min
    //   else:
    //     alpha   = clamp((E_max - E_pair) / energy_range, 0, 1)
    //     k_pair  = (1 - alpha) * k_max + alpha * k_min
    // with k_max = spring_constant_, k_min = 0.1 * k_max,
    // E_ref = min(reactant.E, product.E), E_max = max over the path
    // including endpoints. Saddle-adjacent springs get k_max (alpha
    // = 0); basin-adjacent springs collapse to k_min (alpha = 1).
    //
    // Per-image NEB spring force with two distinct adjacent k's:
    //   F_spring(i) = (k_+ * d_+ - k_- * d_-) * tau
    // where k_+ is the spring between images i and i+1, k_- between
    // images i-1 and i.
    const int n = numImages();
    const double k_max = spring_constant_;
    const double k_min =
        (spring_constant_min_ >= 0.0) ? spring_constant_min_ : 0.1 * k_max;
    // Energy weighting only on a fully measured (or fully legacy) profile.
    // Enabling it on GP-OIE bands (measured endpoints, predicted interior)
    // was tried on 2026-09-07 and rejected: eOn's rule weights against the
    // lower endpoint, so on an exothermic cell (02_hcch, product 2.2 eV
    // below the reactant) every image crowded onto the reactant plateau,
    // the descent was left to two images, and the climbing image settled
    // on a 0.107 eV plateau saddle while the 0.21 eV ridge sat unresolved
    // between them. The band's resolution is set at refinement time by the
    // chord-leak equidistribution instead (resamplePathByRestLengths).
    const bool any_measured =
        std::any_of(images_.begin(), images_.end(),
                    [](const Image& image) { return image.evaluated; });
    const bool complete_measured_profile =
        std::all_of(images_.begin(), images_.end(), [](const Image& image) {
            return std::isfinite(image.energy) && image.evaluated;
        });
    const bool finite_legacy_profile =
        !any_measured &&
        std::all_of(images_.begin(), images_.end(), [](const Image& image) {
            return std::isfinite(image.energy);
        });
    const bool use_energy_weighting =
        energy_weighted_springs_ &&
        (complete_measured_profile || finite_legacy_profile);

    // eOn's weighted-spring strategy scales the stiffness over the full
    // reaction-energy interval, using the lower endpoint as its reference.
    // Ordered comparisons raise invalid on a quiet NaN, so the reduction
    // runs only when every image energy is already known finite. That is
    // also the only case that weights springs; kSpring does not read
    // these values otherwise.
    double E_ref = 0.0;
    double E_max = 0.0;
    if (use_energy_weighting) {
        E_ref = std::min(images_[0].energy, images_[n - 1].energy);
        E_max = E_ref;
        for (int i = 0; i < n; ++i) {
            E_max = std::max(E_max, images_[i].energy);
        }
    }
    const double energy_range = E_max - E_ref;

    auto kSpring = [&](int j) -> double {
        // Spring between images j-1 and j; j is the "upper" image
        // for index purposes. Valid for j in [1, n-1].
        if (!use_energy_weighting) return k_max;
        const double E_pair =
            std::max(images_[j].energy, images_[j - 1].energy);
        if (energy_range < 1e-10) return k_min;
        if (E_pair <= E_ref) return k_min;
        double alpha = (E_max - E_pair) / energy_range;
        if (alpha < 0.0) alpha = 0.0;
        if (alpha > 1.0) alpha = 1.0;
        return (1.0 - alpha) * k_max + alpha * k_min;
    };

    for (int i = 1; i < n - 1; ++i) {
        const Eigen::Index ncoord = images_[i].positions.size();
        // Non-finite energy, geometry, or true force: sized zero NEB force.
        // tangent() must not abs a non-finite energy, and a non-finite
        // gradient or chord would be written into the band force. A
        // mismatched gradient makes the dot product undefined.
        if (!std::isfinite(images_[i].energy) ||
            !std::isfinite(images_[i - 1].energy) ||
            !std::isfinite(images_[i + 1].energy) ||
            images_[i].gradient.size() != ncoord ||
            !images_[i].gradient.allFinite() ||
            images_[i].positions.size() != ncoord ||
            images_[i - 1].positions.size() != ncoord ||
            images_[i + 1].positions.size() != ncoord ||
            !images_[i].positions.allFinite() ||
            !images_[i - 1].positions.allFinite() ||
            !images_[i + 1].positions.allFinite()) {
            neb_forces_[i] = Eigen::VectorXd::Zero(ncoord);
            continue;
        }
        Eigen::VectorXd tau = tangent(i);
        if (tau.size() != ncoord || !tau.allFinite()) {
            neb_forces_[i] = Eigen::VectorXd::Zero(ncoord);
            continue;
        }
        const Eigen::VectorXd& grad = images_[i].gradient;

        // With a surrogate force variance the tangent component is removed in
        // the Sigma^{-1} metric rather than the Euclidean one; the two agree
        // exactly when the variance is uniform, so this is a strict
        // generalisation of the classical projection above.
        const bool anisotropic =
            hasForceVariance(i) &&
            force_variance_[static_cast<std::size_t>(i)].size() == grad.size();
        // The isotropic branch keeps the original expressions verbatim.
        // 2 P(F) - F is algebraically -grad + 2 (grad.tau) tau, but floating
        // point addition does not associate, so routing the classical case
        // through the general projection would move every existing trajectory
        // in its last bits.
        const auto perpendicular = [&](const Eigen::VectorXd& f) {
            return uasaddle::projectPerpendicularDiagonal(
                f, tau, force_variance_[static_cast<std::size_t>(i)]);
        };

        if (images_[i].is_climbing &&
            climbing_curvature_direction_.size() == tau.size() &&
            climbing_curvature_direction_.allFinite()) {
            // F_CI below assumes a unit tangent in the same space rawTangent
            // builds. A raw curvature vector scales the parallel term by
            // ||mode||^2, and a zero mode would drop the climb entirely.
            Eigen::VectorXd mode = climbing_curvature_direction_;
            clearFixedComponents(mode, moving_atoms_);
            removeNetTranslation(mode);
            projectPhysicalVector(images_[i].positions, mode);
            const double mode_norm = mode.norm();
            if (std::isfinite(mode_norm) && mode_norm > 1e-10) {
                tau = mode / mode_norm;
            }
        }
        if (images_[i].is_climbing) {
            // Climbing image: invert parallel component
            // F_CI = -grad + 2*(grad . tau)*tau
            if (anisotropic) {
                const Eigen::VectorXd force = -grad;
                neb_forces_[i] = 2.0 * perpendicular(force) - force;
            } else {
                double grad_parallel = grad.dot(tau);
                neb_forces_[i] = -grad + 2.0 * grad_parallel * tau;
            }
        } else {
            // Standard NEB: perpendicular true force + parallel spring force
            double grad_parallel = grad.dot(tau);
            // Not a ternary: one arm is an Eigen expression template and the
            // other a materialised vector, and the classical arm has to be the
            // original expression assigned straight into F_perp so it stays
            // bit-identical.
            Eigen::VectorXd F_perp;
            if (anisotropic) {
                F_perp = perpendicular(-grad);
            } else {
                F_perp = -grad + grad_parallel * tau;
            }

            Eigen::VectorXd delta_plus = segmentDisplacement(
                images_[i].positions, images_[i + 1].positions);
            Eigen::VectorXd delta_minus = segmentDisplacement(
                images_[i - 1].positions, images_[i].positions);
            clearFixedComponents(delta_plus, moving_atoms_);
            clearFixedComponents(delta_minus, moving_atoms_);
            removeNetTranslation(delta_plus);
            removeNetTranslation(delta_minus);
            // The springs measure the free chord, or the spring
            // coordinates alone when a set is given.
            const bool restricted_springs = !spring_coordinates_.empty();
            // A missing weight vector is weight 1, the unweighted length.
            const auto spring_weight = [&](std::size_t n) {
                return spring_weights_.empty() ? 1.0 : spring_weights_[n];
            };
            const auto spring_length = [&](const Eigen::VectorXd& delta) {
                double sum = 0.0;
                for (std::size_t n = 0; n < spring_coordinates_.size(); ++n) {
                    const double component = delta(spring_coordinates_[n]);
                    const double weight = spring_weight(n);
                    sum += weight * component * component;
                }
                return std::sqrt(sum);
            };
            const double d_plus = restricted_springs ? spring_length(delta_plus)
                                                     : delta_plus.norm();
            const double d_minus = restricted_springs
                                       ? spring_length(delta_minus)
                                       : delta_minus.norm();
            double F_spring;
            if (static_cast<int>(spring_rest_lengths_.size()) == n - 1) {
                // Rest lengths: uniform k_max, each segment pulled toward
                // its own rest length, so the equilibrium spacing is the
                // rest length plus a common offset.
                const double rest_plus =
                    spring_rest_lengths_[static_cast<std::size_t>(i)];
                const double rest_minus =
                    spring_rest_lengths_[static_cast<std::size_t>(i - 1)];
                F_spring =
                    k_max * ((d_plus - rest_plus) - (d_minus - rest_minus));
            } else if (use_geometric_spring_) {
                // Geometric (cubic-potential) spring: U_s = (k/3)
                // sum ||R_{i+1}-R_i||^3 -> F_par = k*(d_n^2 - d_p^2)
                // tau. Perpendicular cancels exactly; K_eff = 4 k s
                // scales linearly in image spacing so dense meshes
                // auto-soften. Uses a SINGLE k (= spring_constant_,
                // the k_max) instead of the energy-weighted taper.
                F_spring =
                    spring_constant_ * (d_plus * d_plus - d_minus * d_minus);
            } else {
                const double k_plus = kSpring(i + 1);
                const double k_minus = kSpring(i);
                F_spring = k_plus * d_plus - k_minus * d_minus;
            }

            if (restricted_springs) {
                // The spring acts along the tangent restricted to its
                // coordinates; a tangent with no component there leaves
                // nothing for the spring to act on. The same 1e-10 floor
                // as tangent() keeps a roundoff component from overflowing
                // F_spring / restricted before it is multiplied back by tau.
                neb_forces_[i] = F_perp;
                const double restricted = spring_length(tau);
                if (restricted > 1e-10) {
                    const double scale = F_spring / restricted;
                    for (std::size_t n = 0; n < spring_coordinates_.size();
                         ++n) {
                        const auto k = spring_coordinates_[n];
                        neb_forces_[i](k) += scale * spring_weight(n) * tau(k);
                    }
                }
            } else {
                neb_forces_[i] = F_perp + F_spring * tau;
            }
        }
        projectPhysicalVector(images_[i].positions, neb_forces_[i]);
        maskFixedForce(neb_forces_[i]);
    }
}

void NEBPath::setSpringRestLengths(std::vector<double> rest_lengths)
{
    if (rest_lengths.empty()) {
        spring_rest_lengths_.clear();
        return;
    }
    if (static_cast<int>(rest_lengths.size()) != numImages() - 1) {
        throw std::invalid_argument(
            "NEBPath spring rest lengths need one entry per segment");
    }
    for (double rest: rest_lengths) {
        if (!(rest > 0.0) || !std::isfinite(rest)) {
            throw std::invalid_argument(
                "NEBPath spring rest lengths must be positive and finite");
        }
    }
    spring_rest_lengths_ = std::move(rest_lengths);
}

void NEBPath::enableClimbingImage()
{
    for (auto& img: images_) {
        img.is_climbing = false;
    }
    int hi = highestEnergyImageIndex();
    if (detail::interiorAboveHigherEndpoint(*this, hi)) {
        images_[static_cast<std::size_t>(hi)].is_climbing = true;
    }
}

int NEBPath::highestEnergyImageIndex() const
{
    // Highest finite interior energy. A non-finite value is not a
    // candidate, and with none the result is -1. A strict interior local
    // maximum wins only a tie at that highest energy, against a non-strict
    // shoulder; the lowest index breaks any remaining tie. A strict local
    // maximum does not outrank a strictly higher interior energy.
    if (numImages() <= 2) return -1;
    int best_peak = -1;
    double best_peak_e = -std::numeric_limits<double>::infinity();
    int best_any = -1;
    double best_any_e = -std::numeric_limits<double>::infinity();
    for (int i = 1; i < numImages() - 1; ++i) {
        const double e = images_[i].energy;
        if (!std::isfinite(e)) continue;
        if (best_any < 0 || e > best_any_e) {
            best_any_e = e;
            best_any = i;
        }
        const double e_prev = images_[i - 1].energy;
        const double e_next = images_[i + 1].energy;
        const bool local_max = std::isfinite(e_prev) && std::isfinite(e_next) &&
                               e > e_prev && e > e_next;
        if (local_max && (best_peak < 0 || e > best_peak_e ||
                          (e == best_peak_e && i < best_peak))) {
            best_peak_e = e;
            best_peak = i;
        }
    }
    if (best_peak >= 0 && !(best_any_e > best_peak_e)) return best_peak;
    return best_any;
}

int NEBPath::highestEnergyImageIndexPreferring(int preferred) const
{
    // Continuity of the active CI prevents index thrash (which forces OCI
    // bursts to re-seed min-mode every outer), BUT it must never park the
    // climb on a lower saddle when a higher one exists: the saddle is the
    // band's global energy maximum, a property of the PES, not of the image
    // count. Keeping the CI on any local max made the choice resolution-
    // dependent -- a finer band exposes minor interior maxima near the
    // endpoints, and the prior CI sticks to one while the true peak sits far
    // higher (03_h2co at nimages=18: CI parked at a near-reactant bump,
    // forward barrier ~0 while the real TS image was ~3.4 eV). So keep the
    // prior CI only while it remains the band's highest-energy image; the
    // moment a higher peak appears, climb that one.
    if (numImages() <= 2) return -1;
    const int hi = highestEnergyImageIndex();
    if (preferred > 0 && preferred < numImages() - 1 && hi > 0 &&
        std::isfinite(images_[preferred].energy) &&
        images_[preferred].energy >= images_[hi].energy) {
        return preferred;
    }
    return hi;
}

int NEBPath::highestLocalMaximumImageIndex() const
{
    // A strict interior local maximum wins over a higher shoulder that
    // is not strict. With no strict maximum, the highest finite interior
    // energy remains. Non-finite energies are not candidates. Ties keep
    // the highest energy, then the lowest index.
    if (numImages() <= 2) return -1;
    int best_peak = -1;
    double best_peak_e = -std::numeric_limits<double>::infinity();
    int best_any = -1;
    double best_any_e = -std::numeric_limits<double>::infinity();
    for (int i = 1; i < numImages() - 1; ++i) {
        const double e = images_[i].energy;
        if (!std::isfinite(e)) continue;
        if (best_any < 0 || e > best_any_e) {
            best_any_e = e;
            best_any = i;
        }
        const double e_prev = images_[i - 1].energy;
        const double e_next = images_[i + 1].energy;
        const bool local_max = std::isfinite(e_prev) && std::isfinite(e_next) &&
                               e > e_prev && e > e_next;
        if (local_max && (best_peak < 0 || e > best_peak_e ||
                          (e == best_peak_e && i < best_peak))) {
            best_peak_e = e;
            best_peak = i;
        }
    }
    return best_peak >= 0 ? best_peak : best_any;
}

int NEBPath::highestLocalMaximumImageIndexPreferring(int preferred) const
{
    if (numImages() <= 2) return -1;
    const int hi = highestLocalMaximumImageIndex();
    if (preferred > 0 && preferred < numImages() - 1 && hi > 0 &&
        std::isfinite(images_[preferred].energy) &&
        images_[preferred].energy >= images_[hi].energy) {
        return preferred;
    }
    return hi;
}

EigenMatrix NEBPath::intermediatePositions() const
{
    int n_int = numIntermediate();
    int n_coords = static_cast<int>(images_[0].positions.size());
    EigenMatrix R(n_int, n_coords);
    for (int i = 0; i < n_int; ++i) {
        R.row(i) = images_[i + 1].positions.transpose();
    }
    return R;
}

void NEBPath::setFromObservation(const Observation& obs, int start_image)
{
    for (Eigen::Index row = 0; row < obs.R.rows(); ++row) {
        int img_idx = start_image + static_cast<int>(row);
        if (img_idx >= 0 && img_idx < numImages()) {
            images_[img_idx].energy = obs.E(row, 0);
            images_[img_idx].gradient =
                obs.G.row(row).transpose().cast<double>();
            images_[img_idx].evaluated = true;
        }
    }
}

double NEBPath::maxSpacingDeviation() const
{
    const int N = numImages();
    if (N < 3) return 0.0;

    double total = 0.0;
    std::vector<double> seg(N - 1, 0.0);
    for (int i = 0; i < N - 1; ++i) {
        Eigen::VectorXd delta =
            segmentDisplacement(images_[i].positions, images_[i + 1].positions);
        clearFixedComponents(delta, moving_atoms_);
        removeNetTranslation(delta);
        seg[i] = springArcLength(delta, spring_coordinates_, spring_weights_);
        total += seg[i];
    }
    if (!std::isfinite(total)) return std::numeric_limits<double>::quiet_NaN();
    if (total < 1e-30) return 0.0;
    const double h = total / static_cast<double>(N - 1);
    double max_dev = 0.0;
    for (int i = 0; i < N - 1; ++i) {
        max_dev = std::max(max_dev, std::abs(seg[i] - h) / h);
    }
    return max_dev;
}

double NEBPath::maxMetricSpacingDeviation(
    const std::vector<Eigen::MatrixXd>& segment_metric_factors) const
{
    const int N = numImages();
    if (N < 3) return 0.0;
    const Eigen::Index dof = images_[0].positions.size();
    if (static_cast<int>(segment_metric_factors.size()) != N - 1) {
        throw std::invalid_argument(
            "NEBPath metric spacing requires one factor per segment");
    }

    double total = 0.0;
    std::vector<double> seg(static_cast<std::size_t>(N - 1), 0.0);
    for (int i = 0; i < N - 1; ++i) {
        const Eigen::MatrixXd& B =
            segment_metric_factors[static_cast<std::size_t>(i)];
        if (B.cols() != dof || B.rows() == 0 || !B.allFinite()) {
            throw std::invalid_argument(
                "NEBPath metric factor has incompatible shape or non-finite "
                "entries");
        }
        Eigen::VectorXd delta =
            segmentDisplacement(images_[i].positions, images_[i + 1].positions);
        clearFixedComponents(delta, moving_atoms_);
        seg[static_cast<std::size_t>(i)] = (B * delta).norm();
        total += seg[static_cast<std::size_t>(i)];
    }
    if (total <= std::numeric_limits<double>::min()) return 0.0;
    const double h = total / static_cast<double>(N - 1);
    double max_dev = 0.0;
    for (double length: seg) {
        max_dev = std::max(max_dev, std::abs(length - h) / h);
    }
    return max_dev;
}

double NEBPath::reparametrizeByArcLength()
{
    const int N = numImages();
    if (N < 3) return 0.0;

    // Cumulative arc length along the current chain.
    std::vector<double> s(N, 0.0);
    for (int i = 1; i < N; ++i) {
        Eigen::VectorXd delta =
            segmentDisplacement(images_[i - 1].positions, images_[i].positions);
        clearFixedComponents(delta, moving_atoms_);
        removeNetTranslation(delta);
        s[i] = s[i - 1] +
               springArcLength(delta, spring_coordinates_, spring_weights_);
    }
    return reparametrizeFromCumulativeArc(s);
}

double NEBPath::reparametrizeByArcLengthKeepingImage(int anchor_index)
{
    const int N = numImages();
    if (N < 3) return 0.0;

    std::vector<double> s(N, 0.0);
    for (int i = 1; i < N; ++i) {
        Eigen::VectorXd delta =
            segmentDisplacement(images_[i - 1].positions, images_[i].positions);
        clearFixedComponents(delta, moving_atoms_);
        removeNetTranslation(delta);
        s[i] = s[i - 1] +
               springArcLength(delta, spring_coordinates_, spring_weights_);
    }
    return reparametrizeFromCumulativeArc(s, anchor_index);
}

double NEBPath::reparametrizeByMetricArcLength(
    const std::vector<Eigen::MatrixXd>& segment_metric_factors)
{
    const int N = numImages();
    if (N < 3) return 0.0;
    const Eigen::Index dof = images_[0].positions.size();
    if (static_cast<int>(segment_metric_factors.size()) != N - 1) {
        throw std::invalid_argument(
            "NEBPath metric reparameterization requires one factor per "
            "segment");
    }

    std::vector<double> s(N, 0.0);
    for (int i = 1; i < N; ++i) {
        const Eigen::MatrixXd& B =
            segment_metric_factors[static_cast<std::size_t>(i - 1)];
        if (B.cols() != dof || B.rows() == 0 || !B.allFinite()) {
            throw std::invalid_argument(
                "NEBPath metric factor has incompatible shape or non-finite "
                "entries");
        }
        Eigen::VectorXd delta =
            segmentDisplacement(images_[i - 1].positions, images_[i].positions);
        clearFixedComponents(delta, moving_atoms_);
        s[i] = s[i - 1] + (B * delta).norm();
    }
    return reparametrizeFromCumulativeArc(s);
}

double NEBPath::reparametrizeByMetricArcLengthKeepingImage(
    const std::vector<Eigen::MatrixXd>& segment_metric_factors,
    int anchor_index)
{
    const int N = numImages();
    if (N < 3) return 0.0;
    const Eigen::Index dof = images_[0].positions.size();
    if (static_cast<int>(segment_metric_factors.size()) != N - 1) {
        throw std::invalid_argument(
            "NEBPath metric reparameterization requires one factor per "
            "segment");
    }

    std::vector<double> s(N, 0.0);
    for (int i = 1; i < N; ++i) {
        const Eigen::MatrixXd& B =
            segment_metric_factors[static_cast<std::size_t>(i - 1)];
        if (B.cols() != dof || B.rows() == 0 || !B.allFinite()) {
            throw std::invalid_argument(
                "NEBPath metric factor has incompatible shape or non-finite "
                "entries");
        }
        Eigen::VectorXd delta =
            segmentDisplacement(images_[i - 1].positions, images_[i].positions);
        clearFixedComponents(delta, moving_atoms_);
        s[i] = s[i - 1] + (B * delta).norm();
    }
    return reparametrizeFromCumulativeArc(s, anchor_index);
}

std::vector<Eigen::MatrixXd> NEBPath::inverseDistanceSegmentMetricFactors(
    const int n_atoms) const
{
    return inverseDistanceSegmentMetricFactors(n_atoms, {});
}

std::vector<Eigen::MatrixXd> NEBPath::inverseDistanceSegmentMetricFactors(
    const int n_atoms, const std::vector<char>& moving_atoms) const
{
    const int N = numImages();
    if (N < 2) return {};
    if (n_atoms < 2) {
        throw std::invalid_argument(
            "NEBPath inverse-distance metric requires at least two atoms");
    }
    const Eigen::Index dof = images_[0].positions.size();
    if (dof != static_cast<Eigen::Index>(3 * n_atoms)) {
        throw std::invalid_argument(
            "NEBPath inverse-distance metric atom count does not match "
            "coordinates");
    }
    if (!moving_atoms.empty() &&
        static_cast<int>(moving_atoms.size()) != n_atoms) {
        throw std::invalid_argument(
            "NEBPath inverse-distance moving-atom mask size mismatch");
    }
    std::vector<std::pair<int, int>> active_pairs;
    active_pairs.reserve(static_cast<std::size_t>(n_atoms * (n_atoms - 1) / 2));
    for (int a = 0; a < n_atoms; ++a) {
        const bool a_active =
            moving_atoms.empty() || moving_atoms[static_cast<std::size_t>(a)];
        for (int b = a + 1; b < n_atoms; ++b) {
            const bool b_active = moving_atoms.empty() ||
                                  moving_atoms[static_cast<std::size_t>(b)];
            if (a_active || b_active) active_pairs.emplace_back(a, b);
        }
    }
    if (active_pairs.empty()) {
        throw std::invalid_argument(
            "NEBPath inverse-distance metric has no active atom pairs");
    }
    const Eigen::Index n_pairs = static_cast<Eigen::Index>(active_pairs.size());
    std::vector<Eigen::MatrixXd> factors(static_cast<std::size_t>(N - 1));

    for (int seg = 0; seg < N - 1; ++seg) {
        // Geodesic IDPP measures q_ab = 1/r_ab on the minimum image. When
        // periodic_ is set, the midpoint is images_[seg].positions +
        // 0.5 * segmentDisplacement, so an atom stored across a cell edge
        // is not averaged through the box centre, and the pair vector is
        // periodic_box_.displacement. molecularRigidMotion() is false on a
        // lattice. A non-periodic segment keeps the base branch: the rigid
        // chord when molecularRigidMotion() is set, and the Cartesian
        // average when it is not. Both stay bit for bit with the unfixed
        // body.
        Eigen::VectorXd midpoint;
        if (periodic_ || molecularRigidMotion()) {
            midpoint = images_[seg].positions +
                       0.5 * segmentDisplacement(images_[seg].positions,
                                                 images_[seg + 1].positions);
        } else {
            midpoint =
                0.5 * (images_[seg].positions + images_[seg + 1].positions);
        }
        // Fixed atoms stay at the segment start, the midpoint of the
        // masked chord. An empty mask leaves the stored midpoint.
        const std::vector<char>& midpoint_mask =
            moving_atoms.empty() ? moving_atoms_ : moving_atoms;
        holdFixedAtoms(midpoint, midpoint_mask, images_[seg].positions);
        if (midpoint.size() != dof || !midpoint.allFinite()) {
            throw std::invalid_argument(
                "NEBPath inverse-distance metric received invalid coordinates");
        }

        Eigen::MatrixXd B = Eigen::MatrixXd::Zero(n_pairs, dof);
        Eigen::Index row = 0;
        for (const auto& pair: active_pairs) {
            const int a = pair.first;
            const int b = pair.second;
            const Eigen::Vector3d Ra = midpoint.segment<3>(3 * a);
            const Eigen::Vector3d Rb = midpoint.segment<3>(3 * b);
            const Eigen::Vector3d d =
                periodic_ ? periodic_box_.displacement(Ra, Rb) : (Rb - Ra);
            const double r2 = d.squaredNorm();
            if (r2 <= std::numeric_limits<double>::min()) {
                throw std::invalid_argument(
                    "NEBPath inverse-distance metric has a degenerate atom "
                    "pair");
            }
            const double inv_r3 = 1.0 / (r2 * std::sqrt(r2));
            const Eigen::Vector3d grad_a = inv_r3 * d;
            B.block<1, 3>(row, 3 * a) = grad_a.transpose();
            B.block<1, 3>(row, 3 * b) = -grad_a.transpose();
            ++row;
        }
        factors[static_cast<std::size_t>(seg)] = std::move(B);
    }

    return factors;
}

void NEBPath::invalidateResampledImage(int index)
{
    const Eigen::Index dof = images_[0].positions.size();
    images_[index].energy = 0.0;
    if (images_[index].gradient.size() == dof) {
        images_[index].gradient.setZero();
    }
    images_[index].evaluated = false;
    images_[index].posterior_variance = std::numeric_limits<double>::infinity();
    if (static_cast<std::size_t>(index) < force_variance_.size()) {
        force_variance_[static_cast<std::size_t>(index)].resize(0);
    }
}

double NEBPath::reparametrizeByInverseDistanceGeodesicArcLength(int n_atoms)
{
    return reparametrizeByInverseDistanceGeodesicArcLength(n_atoms, {});
}

double NEBPath::reparametrizeByInverseDistanceGeodesicArcLength(
    int n_atoms, const std::vector<char>& moving_atoms)
{
    return reparametrizeByInverseDistanceGeodesicArcLengthKeepingImage(
        n_atoms, moving_atoms, -1);
}

double NEBPath::reparametrizeByInverseDistanceGeodesicArcLengthKeepingImage(
    int n_atoms, const std::vector<char>& moving_atoms, int anchor_index)
{
    const int N = numImages();
    if (N < 3) return 0.0;
    const Eigen::Index dof = images_[0].positions.size();
    const std::vector<char>& active_mask =
        moving_atoms.empty() ? moving_atoms_ : moving_atoms;
    const auto system = makeInverseDistanceSystem(
        n_atoms, dof, active_mask, periodic_ ? &periodic_box_ : nullptr);
    const bool keep_anchor = anchor_index > 0 && anchor_index < N - 1;

    std::vector<Eigen::VectorXd> orig(static_cast<std::size_t>(N));
    std::vector<Eigen::VectorXd> q(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        orig[static_cast<std::size_t>(i)] = images_[i].positions;
        if (orig[static_cast<std::size_t>(i)].size() != dof ||
            !orig[static_cast<std::size_t>(i)].allFinite()) {
            throw std::invalid_argument(
                "NEBPath inverse-distance geodesic received invalid "
                "coordinates");
        }
        Eigen::VectorXd frame = orig[static_cast<std::size_t>(i)];
        holdFixedAtoms(frame, active_mask, orig[0]);
        q[static_cast<std::size_t>(i)] = system.values(frame);
    }

    std::vector<double> s(static_cast<std::size_t>(N), 0.0);
    for (int i = 1; i < N; ++i) {
        s[static_cast<std::size_t>(i)] = s[static_cast<std::size_t>(i - 1)] +
                                         (q[static_cast<std::size_t>(i)] -
                                          q[static_cast<std::size_t>(i - 1)])
                                             .norm();
    }
    const double total = s.back() - s.front();
    if (total <= std::numeric_limits<double>::min()) return 0.0;
    // Rest lengths are fractions of this q-space arc, including on each side
    // of an anchor. Without them the chain stays equally spaced in q.
    const std::vector<double> rest_targets =
        restLengthSegmentTargets(s, spring_rest_lengths_, anchor_index);
    const double max_dev =
        rest_targets.empty()
            ? spacingDeviationFromCumulativeArc(s, anchor_index)
            : deviationFromSegmentTargets(s, rest_targets);
    if (max_dev <= std::sqrt(std::numeric_limits<double>::epsilon())) {
        return max_dev;
    }

    for (int j = 1; j < N - 1; ++j) {
        if (keep_anchor && j == anchor_index) continue;
        const double s_target = rest_targets.empty()
                                    ? targetArcForImage(s, j, anchor_index)
                                    : cumulativeTargetArc(s, rest_targets, j);
        int k = 0;
        while (k < N - 2 && s[static_cast<std::size_t>(k + 1)] < s_target) {
            ++k;
        }
        const double denom =
            s[static_cast<std::size_t>(k + 1)] - s[static_cast<std::size_t>(k)];
        const double alpha =
            (denom > std::numeric_limits<double>::min())
                ? (s_target - s[static_cast<std::size_t>(k)]) / denom
                : 0.0;
        const Eigen::VectorXd q_target =
            q[static_cast<std::size_t>(k)] +
            alpha * (q[static_cast<std::size_t>(k + 1)] -
                     q[static_cast<std::size_t>(k)]);
        Eigen::VectorXd start =
            orig[static_cast<std::size_t>(k)] +
            alpha * segmentDisplacement(orig[static_cast<std::size_t>(k)],
                                        orig[static_cast<std::size_t>(k + 1)]);
        holdFixedAtoms(start, active_mask, orig[0]);
        Eigen::VectorXd placed = alignMolecularGeometry(
            orig[static_cast<std::size_t>(j)],
            solveInverseDistanceTarget(system, start, q_target));
        holdFixedAtoms(placed, active_mask, orig[0]);
        images_[j].positions = placed;
        pinFixedAtoms(images_[j].positions);
        invalidateResampledImage(j);
    }

    for (int i = 1; i < N - 1; ++i) {
        if (neb_forces_[i].size() == dof) {
            neb_forces_[i].setZero();
        }
    }

    return max_dev;
}

Eigen::VectorXd NEBPath::inverseDistanceGeodesicStep(
    int n_atoms, const std::vector<char>& moving_atoms,
    const Eigen::VectorXd& positions, const Eigen::VectorXd& cartesian_step,
    const std::array<double, 9>* cell)
{
    if (positions.size() != cartesian_step.size()) {
        throw std::invalid_argument(
            "NEBPath inverse-distance geodesic step size mismatch");
    }
    if (!positions.allFinite() || !cartesian_step.allFinite()) {
        throw std::invalid_argument(
            "NEBPath inverse-distance geodesic step received invalid "
            "coordinates");
    }
    gpr::geometry::PairBox periodic_box;
    const bool periodic =
        cell != nullptr && gpr::geometry::cellIsMicLattice(cell->data());
    if (periodic) periodic_box.reset(cell->data());
    const auto system =
        makeInverseDistanceSystem(n_atoms, positions.size(), moving_atoms,
                                  periodic ? &periodic_box : nullptr);
    Eigen::VectorXd active_step(
        static_cast<Eigen::Index>(system.active_columns.size()));
    Eigen::VectorXd start = positions;
    for (Eigen::Index col = 0; col < active_step.size(); ++col) {
        const Eigen::Index full_col =
            system.active_columns[static_cast<std::size_t>(col)];
        active_step(col) = cartesian_step(full_col);
        start(full_col) += cartesian_step(full_col);
    }
    const Eigen::VectorXd target =
        system.values(positions) +
        system.jacobianActive(positions) * active_step;
    return solveInverseDistanceTarget(system, start, target);
}

Eigen::VectorXd NEBPath::inverseDistanceGeodesicInterpolate(
    int n_atoms, const std::vector<char>& moving_atoms,
    const Eigen::VectorXd& left, const Eigen::VectorXd& right, double alpha,
    const std::array<double, 9>* cell)
{
    if (left.size() != right.size()) {
        throw std::invalid_argument(
            "NEBPath inverse-distance interpolation size mismatch");
    }
    if (!left.allFinite() || !right.allFinite() || !std::isfinite(alpha)) {
        throw std::invalid_argument(
            "NEBPath inverse-distance interpolation received invalid "
            "coordinates");
    }
    if (alpha < 0.0 || alpha > 1.0) {
        throw std::invalid_argument(
            "NEBPath inverse-distance interpolation requires alpha in [0, 1]");
    }
    if (alpha == 0.0) return left;

    gpr::geometry::PairBox periodic_box;
    const bool periodic =
        cell != nullptr && gpr::geometry::cellIsMicLattice(cell->data());
    if (periodic) periodic_box.reset(cell->data());
    const auto system = makeInverseDistanceSystem(
        n_atoms, left.size(), moving_atoms, periodic ? &periodic_box : nullptr);
    Eigen::VectorXd right_active = left;
    Eigen::VectorXd start = left;
    for (Eigen::Index col = 0;
         col < static_cast<Eigen::Index>(system.active_columns.size()); ++col) {
        const Eigen::Index full_col =
            system.active_columns[static_cast<std::size_t>(col)];
        right_active(full_col) = right(full_col);
        if (periodic) {
            const Eigen::Index origin = full_col - full_col % 3;
            const Eigen::Vector3d from = left.segment<3>(origin);
            const Eigen::Vector3d to = right.segment<3>(origin);
            const Eigen::Vector3d chord = periodic_box.displacement(from, to);
            start(full_col) =
                left(full_col) + alpha * chord(static_cast<int>(full_col % 3));
        } else {
            start(full_col) =
                (1.0 - alpha) * left(full_col) + alpha * right(full_col);
        }
    }
    if (alpha == 1.0) return right_active;

    const Eigen::VectorXd target = (1.0 - alpha) * system.values(left) +
                                   alpha * system.values(right_active);
    return solveInverseDistanceTarget(system, start, target);
}

double NEBPath::reparametrizeFromCumulativeArc(const std::vector<double>& s)
{
    return reparametrizeFromCumulativeArc(s, -1);
}

double NEBPath::reparametrizeFromCumulativeArc(const std::vector<double>& s,
                                               int anchor_index)
{
    const int N = numImages();
    if (N < 3) return 0.0;
    if (static_cast<int>(s.size()) != N) {
        throw std::invalid_argument(
            "NEBPath cumulative arc vector size must match the path");
    }
    for (double arc: s) {
        if (!std::isfinite(arc)) {
            throw std::invalid_argument(
                "NEBPath cumulative arc contains non-finite entries");
        }
    }
    for (int i = 1; i < N; ++i) {
        if (s[i] < s[i - 1]) {
            throw std::invalid_argument(
                "NEBPath cumulative arc must be non-decreasing");
        }
    }
    for (int i = 0; i < N; ++i) {
        if (!images_[i].positions.allFinite()) {
            throw std::invalid_argument(
                "NEBPath image positions contain non-finite entries");
        }
    }

    const Eigen::Index dof = images_[0].positions.size();
    const double L = s[N - 1];
    if (L <= std::numeric_limits<double>::min()) return 0.0;
    const bool keep_anchor = anchor_index > 0 && anchor_index < N - 1;
    const double left_length = keep_anchor ? (s[anchor_index] - s[0]) : L;
    const double right_length = keep_anchor ? (s[N - 1] - s[anchor_index]) : L;
    const bool resample_left =
        !keep_anchor || left_length > std::numeric_limits<double>::min();
    const bool resample_right =
        !keep_anchor || right_length > std::numeric_limits<double>::min();

    // Target cumulative fractions c_j: the rest-length fractions when
    // spring rest lengths are set, equal spacing otherwise. With an anchor
    // each side keeps its own arc and the fractions are renormalised on it.
    std::vector<double> c(N, 0.0);
    if (static_cast<int>(spring_rest_lengths_.size()) == N - 1) {
        double total = 0.0;
        for (double rest: spring_rest_lengths_)
            total += rest;
        for (int i = 1; i < N; ++i)
            c[i] =
                c[i - 1] +
                spring_rest_lengths_[static_cast<std::size_t>(i - 1)] / total;
    } else {
        for (int i = 0; i < N; ++i)
            c[i] = static_cast<double>(i) / static_cast<double>(N - 1);
    }
    c[N - 1] = 1.0;
    std::vector<double> target(N - 1, 0.0);
    if (keep_anchor) {
        const double c_a = c[anchor_index];
        for (int i = 0; i < N - 1; ++i) {
            if (i < anchor_index) {
                target[i] = (c_a > 0.0) ? (c[i + 1] - c[i]) / c_a * left_length
                                        : s[i + 1] - s[i];
            } else {
                target[i] = (c_a < 1.0)
                                ? (c[i + 1] - c[i]) / (1.0 - c_a) * right_length
                                : s[i + 1] - s[i];
            }
        }
    } else {
        for (int i = 0; i < N - 1; ++i)
            target[i] = (c[i + 1] - c[i]) * L;
    }

    double max_dev = 0.0;
    for (int i = 0; i < N - 1; ++i) {
        if (target[i] > std::numeric_limits<double>::min()) {
            max_dev = std::max(
                max_dev, std::abs((s[i + 1] - s[i]) - target[i]) / target[i]);
        }
    }

    std::vector<Eigen::VectorXd> orig(N);
    for (int i = 0; i < N; ++i)
        orig[i] = images_[i].positions;

    // Piecewise-linear resampling: for interior image j, locate
    // segment [k, k+1] with s[k] <= s_target_j < s[k+1] and linearly
    // interpolate. Endpoint segments are exact (s[0] = 0, s[N-1] = L)
    // so j=1 and j=N-2 are not edge cases.
    for (int j = 1; j < N - 1; ++j) {
        if (keep_anchor && j == anchor_index) continue;
        if (keep_anchor && j < anchor_index && !resample_left) continue;
        if (keep_anchor && j > anchor_index && !resample_right) continue;
        double s_target =
            (keep_anchor && j > anchor_index) ? s[anchor_index] : s[0];
        const int start_i =
            (keep_anchor && j > anchor_index) ? anchor_index : 0;
        for (int i = start_i; i < j; ++i)
            s_target += target[i];
        int k = (keep_anchor && j > anchor_index) ? anchor_index : 0;
        const int k_max =
            (keep_anchor && j < anchor_index) ? (anchor_index - 1) : (N - 2);
        while (k < k_max && s[k + 1] < s_target)
            ++k;
        const double denom = s[k + 1] - s[k];
        const double alpha = (denom > std::numeric_limits<double>::min())
                                 ? (s_target - s[k]) / denom
                                 : 0.0;
        images_[j].positions = alignMolecularGeometry(
            orig[j],
            orig[k] + alpha * segmentDisplacement(orig[k], orig[k + 1]));
        pinFixedAtoms(images_[j].positions);
        invalidateResampledImage(j);
    }

    // The cached NEB forces are now stale (positions moved); zero
    // them so a caller that forgets to call computeNEBForces() gets a
    // visibly-broken zero step rather than a silently wrong stale one.
    for (int i = 1; i < N - 1; ++i) {
        if (neb_forces_[i].size() == dof) {
            neb_forces_[i].setZero();
        }
    }

    return max_dev;
}

}  // namespace neb
}  // namespace gpr
