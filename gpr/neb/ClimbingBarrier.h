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
// force tolerance can tell. The barrier then stands in front of them, also
// when one of them lies a little above the endpoint: with no force left it
// would never climb out of the well.
//
// A band without a barrier runs up a slope and ends on it.
//
// The top of a barrier can have minima of its own. An image that rests in one
// of them has a small force as well, and only a measured Hessian shows that it
// is not at the saddle. leaveMinimum then takes it to the maximum beside it.
namespace gpr::neb::detail {

/// Difference between the energies of two images that says nothing: what a
/// thousandth of the force tolerance makes on the way between them. On a
/// plateau it is rounding, or the last trace of a barrier far away.
static inline double negligibleRise(const NEBPath& path, int from, int to)
{
    return 1.0e-3 * path.convergenceForceTolerance() *
           path.imageDisplacement(from, to).norm();
}

/// True when the energy of an image exceeds that of another one by more than
/// a negligible rise.
static inline bool liesAbove(const NEBPath& path, int index, int other)
{
    return path.image(index).energy >
           path.image(other).energy + negligibleRise(path, other, index);
}

/// Climbing inverts the parallel true force and drops the spring. That step
/// is for a barrier, so the image has to lie above both endpoints. A monotonic
/// band, or one that only ties the higher endpoint, keeps the spring on every
/// interior image.
static inline bool interiorAboveHigherEndpoint(const NEBPath& path, int index)
{
    const int last = path.numImages() - 1;
    if (index <= 0 || index >= last) return false;
    for (const int i: {0, index, last}) {
        if (!std::isfinite(path.image(i).energy)) return false;
    }
    return liesAbove(path, index, 0) && liesAbove(path, index, last);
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
///
/// A flat valley has no slope that leads down to the endpoint either, but
/// what is left of the drop is negligible there.
static inline bool inEndpointWell(const NEBPath& path, int index, int end)
{
    const Eigen::VectorXd way = path.imageDisplacement(index, end);
    const Eigen::VectorXd& gradient = path.image(index).gradient;
    return gradient.size() == way.size() &&
           path.image(index).energy + gradient.dot(way) <=
               path.image(end).energy + negligibleRise(path, index, end);
}

/// True when the force of an image passes the tolerance of the search.
static inline bool imageAtRest(const NEBPath& path, int index)
{
    const Image& image = path.image(index);
    return image.gradient.size() == image.positions.size() &&
           path.saddleForce(index) <= path.convergenceForceTolerance();
}

/// Largest slope that counts as none between an image and an endpoint: the
/// force tolerance, and at an endpoint that is not at rest the slope that it
/// has toward the image.
static inline double residualSlope(const NEBPath& path, int index, int end)
{
    return path.convergenceForceTolerance() +
           std::max(0.0, -slopeAlongSegment(path, end, index));
}

/// True when the energy of an image is that of an endpoint, as far as the
/// residual slope can tell.
static inline bool energyLevelWithEndpoint(const NEBPath& path, int index,
                                           int end)
{
    const double rise = path.image(end).energy - path.image(index).energy;
    return std::abs(rise) <= residualSlope(path, index, end) *
                                 path.imageDisplacement(index, end).norm();
}

/// True when an image is level with an endpoint: neither the mean slope from
/// it to the endpoint nor the slope at the image exceeds the residual one.
///
/// An image at rest needs no small slope. The tolerance is for the force on
/// one atom, and the slope along the segment adds up over the atoms that move
/// together. At rest above the endpoint and in its well, an image is level
/// with it for the same reason, whatever the mean slope is.
static inline bool levelWithEndpoint(const NEBPath& path, int index, int end)
{
    const bool at_rest = imageAtRest(path, index);
    if (at_rest && path.image(index).energy >= path.image(end).energy &&
        inEndpointWell(path, index, end))
        return true;
    return energyLevelWithEndpoint(path, index, end) &&
           (at_rest || std::abs(slopeAlongSegment(path, index, end)) <=
                           residualSlope(path, index, end));
}

/// True when the energy of an image is that of an endpoint and falls toward
/// it. The image has a maximum in front of it then.
static inline bool fallsTowardEndpoint(const NEBPath& path, int index, int end)
{
    return energyLevelWithEndpoint(path, index, end) &&
           slopeAlongSegment(path, index, end) <
               -residualSlope(path, index, end);
}

/// The endpoint in whose well an image lies, or -1. The image is next to that
/// endpoint, or no measured image separates them. One that is level with the
/// endpoint does not, and one that is higher than this image shows that the
/// barrier is there and not here. One that is farther from the endpoint than
/// this image is not between them: the band has folded.
static inline int wellAroundImage(const NEBPath& path, int index)
{
    const int last = path.numImages() - 1;
    if (index <= 0 || index >= last) return -1;
    for (const int end: {0, last}) {
        const int inward = end == 0 ? 1 : -1;
        const double distance = path.imageDisplacement(index, end).norm();
        const auto separates = [&](int beside) {
            return path.image(beside).evaluated &&
                   !levelWithEndpoint(path, beside, end) &&
                   !liesAbove(path, beside, index) &&
                   path.imageDisplacement(beside, end).norm() < distance;
        };
        int beside = end + inward;
        while (beside != index && !separates(beside))
            beside += inward;
        if (beside == index && inEndpointWell(path, index, end)) return end;
    }
    return -1;
}

/// True when an image lies in the well of an endpoint. A small force there
/// says that the image has come close to that minimum. Its energy can exceed
/// the energy of the endpoint, which is a minimum only within the tolerance
/// of its own relaxation.
static inline bool restsInEndpointWell(const NEBPath& path, int index)
{
    return wellAroundImage(path, index) >= 0;
}

/// True when an image can stand for the saddle: it lies above both endpoints,
/// and not in the well of one of them.
static inline bool standsOnBarrier(const NEBPath& path, int index)
{
    return interiorAboveHigherEndpoint(path, index) &&
           !restsInEndpointWell(path, index);
}

/// True when an image shows the barrier, so that it can climb to the top: it
/// lies above both endpoints, and no measurement says that it is level with
/// the endpoint in whose well it lies. An image on the flank of the barrier
/// has a force that takes it up.
static inline bool showsBarrier(const NEBPath& path, int index)
{
    if (!interiorAboveHigherEndpoint(path, index)) return false;
    const int end =
        path.image(index).evaluated ? wellAroundImage(path, index) : -1;
    return end < 0 || !levelWithEndpoint(path, index, end);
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

/// The endpoint beside a barrier that no interior image shows, or -1.
///
/// The highest image can lie a little above both endpoints, level with the
/// endpoint in whose well it lies: this is the endpoint then. Otherwise it is
/// the higher endpoint, it is a minimum, and every interior image lies below
/// it. An endpoint where bracketBarrier found no barrier does not count.
static inline int hiddenBarrierEndpoint(const NEBPath& path)
{
    const int last = path.numImages() - 1;
    if (last < 2) return -1;
    const int highest = path.highestEnergyImageIndex();
    if (showsBarrier(path, highest)) return -1;
    if (interiorAboveHigherEndpoint(path, highest)) {
        const int end = wellAroundImage(path, highest);
        if (!path.barrierRuledOutBeside(end)) return end;
    }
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
    int image = -1;      ///< The image on the barrier or the moved one, or -1.
    int measured = 0;    ///< Points and images that got a true energy.
    bool found = false;  ///< The image shows the barrier, and climbs.
};

/// Search for the barrier that is hidden beside an endpoint.
///
/// Images beside the endpoint that are level with it, or fall toward it at its
/// energy, have the barrier in front of them. The first other image is on the
/// near side of it. In the gap between the two, an image goes to the middle
/// and is measured there, and again, until it shows the barrier. From there it
/// climbs like any other image. A point below the endpoint is on the near side
/// as well, and one that is level with it or falls toward it on the far side.
///
/// The two sides close in on each other that way. When a fifth of the gap is
/// left between them and no point was higher, the slope ends in the well of
/// the endpoint. A level place can also be a second minimum of the same
/// energy, though, with the barrier behind it. So one point is measured behind
/// the first level point, and in the end one behind each level image. Where
/// that one is not level, the search goes on beside it.
///
/// Without a barrier the image returns to its place, and the path remembers
/// the endpoint: endpoints do not move, so one search asks once.
///
/// The images on the two sides of the gap need a true energy. One that has a
/// prediction is measured where it stands.
///
/// measure(index, point) fills the energy and the gradient of an image that
/// stands at the positions of the point. It returns false for a geometry
/// without a true energy; the image then stays where it was measured last.
template <class Measure>
BarrierBracket bracketBarrier(NEBPath& path, Measure&& measure)
{
    constexpr int max_points = 16;
    constexpr double resolution = 0.2;
    enum class Place { Above, Falling, Level, Below, Unknown };
    BarrierBracket bracket;
    const int end = hiddenBarrierEndpoint(path);
    // Below both endpoints, a prediction beside the endpoint waits until the
    // search measures it.
    if (end < 0 ||
        (!path.image(imageBeside(path, end)).evaluated &&
         !interiorAboveHigherEndpoint(path, path.highestEnergyImageIndex())))
        return bracket;
    const int inward = end == 0 ? 1 : -1;
    const int other = path.numImages() - 1 - end;

    const auto placeOf = [&](int index) {
        if (showsBarrier(path, index)) return Place::Above;
        if (fallsTowardEndpoint(path, index, end)) return Place::Falling;
        return levelWithEndpoint(path, index, end) ? Place::Level
                                                   : Place::Below;
    };
    const auto isBehind = [](Place place) {
        return place == Place::Falling || place == Place::Level;
    };
    const auto measureAt = [&](int index, const Eigen::VectorXd& place) {
        Image point = path.image(index);
        point.positions = place;
        point.evaluated = false;
        if (!measure(index, point)) return false;
        point.evaluated = true;
        path.image(index) = point;
        ++bracket.measured;
        return true;
    };

    // The two sides of the gap: the first image that is not behind the
    // barrier, or the other endpoint, and the place next to it.
    const auto predicted = [&](int index) {
        return index != end && index != other && !path.image(index).evaluated;
    };
    Place place = Place::Level;  // of all points, while none is higher
    int front = end;
    for (;;) {
        front = end + inward;
        while (front != other && isBehind(placeOf(front)))
            front += inward;
        const int side = predicted(front - inward) ? front - inward : front;
        if (!predicted(side)) break;
        const Eigen::VectorXd here = path.image(side).positions;
        if (!measureAt(side, here)) {
            place = Place::Unknown;
            break;
        }
        if (showsBarrier(path, side)) {
            place = Place::Above;
            bracket.image = side;
            break;
        }
    }

    Image home;  // of the image that has moved
    int points = 0;
    const auto homeOf = [&](int index) {
        return index == bracket.image ? home.positions
                                      : path.image(index).positions;
    };
    const auto measureBetween = [&](int index, const Eigen::VectorXd& from,
                                    const Eigen::VectorXd& to) {
        Eigen::VectorXd middle =
            from + 0.5 * path.segmentDisplacement(from, to);
        path.pinFixedAtoms(middle);
        const Image here = path.image(index);
        if (points == max_points || !measureAt(index, middle))
            return Place::Unknown;
        ++points;
        if (bracket.image != index) {
            if (bracket.image > 0) path.image(bracket.image) = home;
            home = here;
            bracket.image = index;
        }
        return placeOf(index);
    };
    // Halves the gap between a place on the near side and one on the far side.
    // in_well says that the far one is a measured place in the well. The gap
    // beside the endpoint stays open until a point is one: up to there the
    // energy rises, and it has to pass a maximum or to become level.
    const auto halve = [&](int index, Eigen::VectorXd below,
                           Eigen::VectorXd level, bool in_well) {
        const auto width = [&] {
            return path.segmentDisplacement(below, level).norm();
        };
        const double narrow = resolution * width();
        bool first = true;
        while (!in_well || width() > narrow) {
            Place middle = measureBetween(index, below, level);
            if (middle == Place::Level && first) {
                first = false;
                const Eigen::VectorXd flat = path.image(index).positions;
                middle = measureBetween(index, flat, level);
                if (middle == Place::Level) {
                    level = flat;
                    in_well = true;
                    continue;
                }
                below = flat;
            }
            if (middle == Place::Above || middle == Place::Unknown)
                return middle;
            if (isBehind(middle)) {
                level = path.image(index).positions;
                in_well = true;
            } else {
                below = path.image(index).positions;
            }
        }
        return Place::Level;
    };

    const int far = front - inward;
    if (place == Place::Level)
        place = halve(front == other ? far : front, homeOf(front), homeOf(far),
                      far != end);
    for (int index = far; index != end && place == Place::Level;
         index -= inward) {
        const Eigen::VectorXd here = homeOf(index);
        const Eigen::VectorXd next = homeOf(index - inward);
        place = measureBetween(index, here, next);
        const Eigen::VectorXd point = path.image(index).positions;
        if (place == Place::Falling)
            place = halve(index, here, point, true);
        else if (place == Place::Below)
            place = halve(index, point, next, index - inward != end);
    }

    bracket.found = place == Place::Above;
    if (!bracket.found && (place == Place::Level || points == max_points)) {
        if (bracket.image > 0) path.image(bracket.image) = home;
        path.ruleOutBarrierBeside(end);
        bracket.image = -1;
    }
    if (bracket.measured > 0) path.computeNEBForces();
    return bracket;
}

/// True when the band has no barrier: every energy is finite, the highest
/// image shows none, and none can be hidden beside an endpoint. A lower image
/// that shows one stands on a lower barrier or on a shoulder, and does not
/// answer for the highest. A non-finite energy leaves the barrier unknown,
/// and a climbing-only stop that finds no climber must keep searching then.
static inline bool bandHasNoInteriorBarrier(const NEBPath& path)
{
    const int last = path.numImages() - 1;
    if (last < 2) return false;
    for (int i = 0; i <= last; ++i) {
        if (!std::isfinite(path.image(i).energy)) return false;
    }
    return !showsBarrier(path, path.highestEnergyImageIndex()) &&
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
