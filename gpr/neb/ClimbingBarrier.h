// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_CLIMBING_BARRIER_H_
#define GPR_NEB_CLIMBING_BARRIER_H_

#include <algorithm>
#include <cmath>
#include <limits>

#include "NEBPath.h"

// Where the barrier of a band is, and which force ends the search.
//
// The barrier is at an interior image above both endpoints, or it is hidden
// beside the higher endpoint. The second case is a strongly endothermic or
// exothermic reaction whose saddle lies closer to that endpoint than the
// images are apart. The higher endpoint is then a minimum above every image,
// so the energy has to pass a maximum on the way into it. No image shows
// that maximum, and none may climb: an image below the endpoint would climb
// onto the endpoint. bracketBarrier puts an image between the others and
// measures it there until it lies above both endpoints.
//
// Images in the well of that endpoint can be level with it, as far as the
// force tolerance can tell. The barrier then stands in front of them.
//
// A band without a barrier runs up a slope and ends on it.
//
// The top of a barrier can have minima of its own. An image that rests in one
// of them has a small force as well, and only a measured Hessian shows that it
// is not at the saddle. leaveMinimum then takes it to the maximum beside it.
namespace gpr::neb::detail {

/// Climbing inverts the parallel true force and drops the spring. That step
/// is for a barrier, so the image has to lie strictly above both endpoints.
/// A monotonic band, or one that only ties the higher endpoint, keeps the
/// spring on every interior image.
static inline bool interiorAboveHigherEndpoint(const NEBPath& path, int index)
{
    const int n = path.numImages();
    if (index <= 0 || index >= n - 1) return false;
    const double energy = path.image(index).energy;
    const double left = path.image(0).energy;
    const double right = path.image(n - 1).energy;
    if (!std::isfinite(energy) || !std::isfinite(left) || !std::isfinite(right))
        return false;
    return energy > std::max(left, right);
}

/// The interior image next to an endpoint.
static inline int imageBeside(const NEBPath& path, int end)
{
    return end == 0 ? 1 : path.numImages() - 2;
}

/// True for the endpoint with the higher energy, and for both when they tie.
static inline bool isHigherEndpoint(const NEBPath& path, int end)
{
    const double energy = path.image(end).energy;
    const double other = path.image(path.numImages() - 1 - end).energy;
    return std::isfinite(energy) && std::isfinite(other) && energy >= other;
}

/// Slope of the energy at one image along the segment to its neighbour. NaN
/// without a gradient, and for two images at one place.
static inline double slopeAlongSegment(const NEBPath& path, int from, int to)
{
    const Eigen::VectorXd segment = path.imageDisplacement(from, to);
    const Eigen::VectorXd& gradient = path.image(from).gradient;
    const double length = segment.norm();
    if (gradient.size() != segment.size() || !(length > 0.0))
        return std::numeric_limits<double>::quiet_NaN();
    return gradient.dot(segment) / length;
}

/// True when an image lies in the well of an endpoint: the energy extrapolated
/// from the slope at the image reaches down to the endpoint or below it, as it
/// does wherever the energy curves upward. At the top of a barrier hardly any
/// slope is left, and the whole drop is still ahead. False without a slope.
static inline bool inEndpointWell(const NEBPath& path, int index, int end)
{
    const Eigen::VectorXd way = path.imageDisplacement(index, end);
    const Eigen::VectorXd& gradient = path.image(index).gradient;
    return gradient.size() == way.size() &&
           path.image(index).energy + gradient.dot(way) <=
               path.image(end).energy;
}

/// True when an image is level with an endpoint, as far as the force tolerance
/// can tell: the slope at the image and the mean slope from there to the
/// endpoint are within it. An endpoint that is not at rest adds the slope
/// that it has toward the image.
static inline bool levelWithEndpoint(const NEBPath& path, int index, int end)
{
    const double endpoint_slope = -slopeAlongSegment(path, end, index);
    const double limit =
        path.convergenceForceTolerance() + std::max(0.0, endpoint_slope);
    const double rise = path.image(end).energy - path.image(index).energy;
    return std::abs(rise) <=
               limit * path.imageDisplacement(index, end).norm() &&
           std::abs(slopeAlongSegment(path, index, end)) <= limit;
}

/// True when an image rests in the well of an endpoint. It is next to that
/// endpoint, or only images that are level with the endpoint lie between
/// them. A small force there says that the image has come close to that
/// minimum. Its energy can exceed the energy of the endpoint, which is a
/// minimum only within the tolerance of its own relaxation.
static inline bool restsInEndpointWell(const NEBPath& path, int index)
{
    const int last = path.numImages() - 1;
    if (index <= 0 || index >= last) return false;
    for (const int end: {0, last}) {
        const int inward = end == 0 ? 1 : -1;
        int beside = end + inward;
        while (beside != index && path.image(beside).evaluated &&
               levelWithEndpoint(path, beside, end))
            beside += inward;
        if (beside == index && inEndpointWell(path, index, end)) return true;
    }
    return false;
}

/// True when an image can stand for the saddle: it lies above both endpoints,
/// and not in the well of one of them.
static inline bool standsOnBarrier(const NEBPath& path, int index)
{
    return interiorAboveHigherEndpoint(path, index) &&
           !restsInEndpointWell(path, index);
}

/// True when the energy rises ever more steeply from the image next to an
/// endpoint up to that endpoint: the measured slope at the image, the mean
/// slope and the slope at the endpoint are positive and grow in this order.
/// The force at the endpoint then belongs to that rise, and is not what a
/// relaxation left over.
static inline bool endsSteepeningRise(const NEBPath& path, int end)
{
    const int index = imageBeside(path, end);
    if (!path.image(index).evaluated) return false;
    const double mean = (path.image(end).energy - path.image(index).energy) /
                        path.imageDisplacement(index, end).norm();
    const double slope = slopeAlongSegment(path, index, end);
    return slope > 0.0 && slope <= mean &&
           mean <= -slopeAlongSegment(path, end, index);
}

/// True when an endpoint is a minimum of the surface: the energy rises from
/// it into the band, or its true force passes the tolerance of the search and
/// no steepening rise ends there. An endpoint without a measured force is not
/// known to be one.
static inline bool endpointIsMinimum(const NEBPath& path, int end)
{
    if (!path.image(end).evaluated) return false;
    const double force = path.saddleForce(end);
    if (!std::isfinite(force)) return false;
    return slopeAlongSegment(path, end, imageBeside(path, end)) > 0.0 ||
           (force <= path.convergenceForceTolerance() &&
            !endsSteepeningRise(path, end));
}

/// The endpoint beside a barrier that no interior image shows, or -1. It is
/// the higher endpoint, it is a minimum, and every interior image lies below
/// it. An endpoint where bracketBarrier found no barrier does not count.
static inline int hiddenBarrierEndpoint(const NEBPath& path)
{
    const int last = path.numImages() - 1;
    if (last < 2 ||
        interiorAboveHigherEndpoint(path, path.highestEnergyImageIndex()))
        return -1;
    const auto hides = [&path](int end) {
        return isHigherEndpoint(path, end) &&
               std::isfinite(path.image(imageBeside(path, end)).energy) &&
               !path.barrierRuledOutBeside(end) && endpointIsMinimum(path, end);
    };
    const bool first_hides = hides(0);
    const bool last_hides = hides(last);
    if (first_hides && last_hides)
        return path.image(1).energy > path.image(last - 1).energy ? 0 : last;
    if (last_hides) return last;
    return first_hides ? 0 : -1;
}

/// What bracketBarrier did.
struct BarrierBracket {
    int image = -1;      ///< The image that moved, or -1.
    int measured = 0;    ///< Points beside the endpoint with a true energy.
    bool found = false;  ///< The image lies above both endpoints, and climbs.
};

/// Search for the hidden barrier beside the higher endpoint. It stands
/// between that endpoint and the first image that is not level with it. An
/// image goes to the middle of a gap and is measured there, and again, until
/// it lies above both endpoints. From there it climbs like any other image.
///
/// Behind each image that is level with the endpoint one point is measured.
/// The gap in front of these images is halved toward the barrier: a point
/// below the endpoint is on the near side of it, and a level one on the far
/// side. The first level point could also be a second minimum of the same
/// energy, with the barrier behind it, so the next point lies there.
///
/// Points below the endpoint and level ones close in on each other that way.
/// When a fifth of the gap is left between them and no point was higher, the
/// slope ends in the well of the endpoint. The image then returns to its
/// place, and the path remembers the endpoint: endpoints do not move, so one
/// search asks once.
///
/// measure(index, point) fills the energy and the gradient of an image that
/// stands at the positions of the point. It returns false for a geometry
/// without a true energy; the image then stays where it was measured last.
template <class Measure>
BarrierBracket bracketBarrier(NEBPath& path, Measure&& measure)
{
    constexpr int max_points = 16;
    constexpr double resolution = 0.2;
    enum class Place { Above, Level, Below, Unknown };
    BarrierBracket bracket;
    const int end = hiddenBarrierEndpoint(path);
    if (end < 0 || !path.image(imageBeside(path, end)).evaluated)
        return bracket;
    const int inward = end == 0 ? 1 : -1;
    const int other = path.numImages() - 1 - end;

    Image home;  // of the image that has moved
    const auto measureBetween = [&](int index, const Eigen::VectorXd& from,
                                    const Eigen::VectorXd& to) {
        Image point = path.image(index);
        point.positions = from + 0.5 * path.segmentDisplacement(from, to);
        path.pinFixedAtoms(point.positions);
        point.evaluated = false;
        if (bracket.measured == max_points || !measure(index, point))
            return Place::Unknown;
        point.evaluated = true;
        if (bracket.image != index) {
            if (bracket.image > 0) path.image(bracket.image) = home;
            home = path.image(index);
            bracket.image = index;
        }
        path.image(index) = point;
        ++bracket.measured;
        if (interiorAboveHigherEndpoint(path, index)) return Place::Above;
        return levelWithEndpoint(path, index, end) ? Place::Level
                                                   : Place::Below;
    };

    Eigen::VectorXd level = path.image(end).positions;
    Eigen::VectorXd below;
    bool in_well = false;  // a point behind the level place is level too
    int index = end;
    Place place = Place::Level;
    while (place == Place::Level) {
        index += inward;
        below = path.image(index).positions;
        if (index == other || !path.image(index).evaluated ||
            !levelWithEndpoint(path, index, end))
            break;
        place = measureBetween(index, below, level);
        if (place == Place::Level) {
            level = below;
            in_well = true;
        } else {
            below = path.image(index).positions;
        }
    }
    if (index == other) index -= inward;
    const auto width = [&] {
        return path.segmentDisplacement(below, level).norm();
    };
    const double narrow = resolution * width();
    while (place != Place::Above && place != Place::Unknown &&
           (!in_well || width() > narrow)) {
        place = measureBetween(index, below, level);
        if (place == Place::Level && !in_well) {
            const Eigen::VectorXd first = path.image(index).positions;
            place = measureBetween(index, first, level);
            in_well = place == Place::Level;
            if (in_well) level = first;
        } else if (place == Place::Level) {
            level = path.image(index).positions;
        }
        if (place == Place::Below) below = path.image(index).positions;
    }

    bracket.found = place == Place::Above;
    if (!bracket.found &&
        (place != Place::Unknown || bracket.measured == max_points)) {
        path.image(bracket.image) = home;
        path.ruleOutBarrierBeside(end);
        bracket.image = -1;
    }
    if (bracket.measured > 0) path.computeNEBForces();
    return bracket;
}

/// True when the band has no barrier: every energy is finite, no interior
/// image lies above both endpoints, and none can be hidden beside the higher
/// endpoint. A non-finite energy leaves the barrier unknown, and a
/// climbing-only stop that finds no climber must keep searching then.
static inline bool bandHasNoInteriorBarrier(const NEBPath& path)
{
    const int last = path.numImages() - 1;
    if (last < 2) return false;
    for (int i = 0; i <= last; ++i) {
        if (!std::isfinite(path.image(i).energy)) return false;
    }
    return !interiorAboveHigherEndpoint(path, path.highestEnergyImageIndex()) &&
           hiddenBarrierEndpoint(path) < 0;
}

/// True while a band with a barrier, or with an unknown one, does not have
/// the given image on it. The image is the climbing one, or -1. A small force
/// elsewhere is then an intermediate minimum, a shoulder or an endpoint, and
/// not the saddle.
static inline bool barrierAwaitsImage(const NEBPath& path, int image)
{
    return !standsOnBarrier(path, image) && !bandHasNoInteriorBarrier(path);
}

/// Force that a search compares with the tolerance once climbing is on.
/// climbing is the climbing image, or -1. band_force is the largest force
/// over the interior images.
///
///  - A climbing image on the barrier stands for the saddle. With
///    climber_only its own force counts, otherwise that of the band.
///  - A band without a barrier stops as a whole.
///  - A band whose barrier still awaits an image does not stop.
static inline double climbingStopForce(const NEBPath& path, int climbing,
                                       double band_force, bool climber_only)
{
    if (barrierAwaitsImage(path, climbing))
        return std::numeric_limits<double>::infinity();
    return climber_only && standsOnBarrier(path, climbing)
               ? path.saddleForce(climbing)
               : band_force;
}

/// The same force while climbing is not on yet. The springs can hold a band
/// at rest with no image at the saddle, so a band with a barrier has to climb
/// first. It stops without that only when its highest image stands on the
/// barrier and has no true force left.
static inline double stopForceBeforeClimbing(const NEBPath& path,
                                             double band_force)
{
    const int highest = path.highestEnergyImageIndex();
    if (barrierAwaitsImage(path, highest))
        return std::numeric_limits<double>::infinity();
    return standsOnBarrier(path, highest)
               ? std::max(band_force, path.saddleForce(highest))
               : band_force;
}

/// Take an image out of a minimum of the surface, where a measured Hessian
/// has no negative mode.
///
/// The energy rises from a minimum on both sides, so it passes a maximum on
/// the way to every neighbour that is not higher. The two energies, the two
/// slopes and the curvature along the way give a quartic for each of the two
/// segments. The image goes to the higher maximum, and has no true energy
/// there. It stays when another image is higher than both maxima.
///
/// Returns whether the highest point belongs to an interior image, which can
/// climb from it. It does not when an endpoint is higher than all of them.
static inline bool leaveMinimum(NEBPath& path, int index,
                                const Eigen::MatrixXd& hessian)
{
    constexpr int grid = 64;
    const int last = path.numImages() - 1;
    Image& image = path.image(index);
    double highest = 0.0;  // above the energy of the image
    bool interior = false;
    for (int i = 0; i <= last; ++i) {
        const double rise = path.image(i).energy - image.energy;
        if (!(rise > highest)) continue;
        highest = rise;
        interior = i > 0 && i < last;
    }
    Eigen::VectorXd top;
    for (const int beside: {index - 1, index + 1}) {
        const Eigen::VectorXd way = path.imageDisplacement(index, beside);
        const double length = way.norm();
        const double rise = path.image(beside).energy - image.energy;
        const double start = length * slopeAlongSegment(path, index, beside);
        const double end = -length * slopeAlongSegment(path, beside, index);
        const double bend = 0.5 * way.dot(hessian * way);
        const double quartic = end + 2.0 * start + bend - 3.0 * rise;
        const double cubic = rise - start - bend - quartic;
        for (int k = 1; k < grid; ++k) {
            const double t = static_cast<double>(k) / grid;
            const double height =
                t * (start + t * (bend + t * (cubic + t * quartic)));
            if (height > highest) {
                highest = height;
                top = image.positions + t * way;
            }
        }
    }
    if (top.size() == 0) return interior;
    path.pinFixedAtoms(top);
    image.positions = top;
    image.evaluated = false;
    return true;
}

}  // namespace gpr::neb::detail

#endif  // GPR_NEB_CLIMBING_BARRIER_H_
