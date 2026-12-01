// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <optional>

#include "GaussianSegments.h"

namespace gpr::quantum {
struct CyclicSoftMode {
    Eigen::VectorXd direction;
    Eigen::MatrixXd centroidCurvature, secondHarmonicCurvature;
    double fundamentalCurvature{}, duration{};
    std::size_t nodes{};
};

/** Fundamental Fourier mode of a uniform cyclic link action, in mass
 * coordinates. Curvatures divide the nodal action Hessian by the link duration.
 * The centroid has exactly one negative direction, the second harmonic is
 * positive, and the lowest fundamental mode is simple. At least five nodes
 * avoid quartic aliasing.
 */
CyclicSoftMode cyclicSoftMode(const gaussian::Segment& link, std::size_t nodes);

struct CyclicQuarticReduction {
    CyclicSoftMode mode;
    Eigen::VectorXd centroidResponse, secondHarmonicResponse;
    double quadraticCoefficient{}, quarticCoefficient{};
    std::optional<double> positiveAmplitude, actionChange;
};

/** Eliminate the centroid and second harmonic through fourth order in
 * amplitude. cubicVV is D^3 V[.,v,v] and quarticVVVV is D^4 V[v,v,v,v], where v
 * is the direction returned by cyclicSoftMode for this link. The physical
 * residual potential supplies these derivatives; a quadratic reference
 * contributes none. S(a)-S(0)=duration*(A*a^2+B*a^4)+O(a^5). A positive B
 * defines a supercritical branch when A<0. This local expansion supplies a
 * seed, not a qualified orbit or a rate. Native forces determine its accuracy
 * and convergence.
 */
CyclicQuarticReduction cyclicQuarticReduction(const gaussian::Segment& link,
                                              std::size_t nodes,
                                              const Eigen::VectorXd& cubicVV,
                                              double quarticVVVV);

std::vector<Eigen::VectorXd> cyclicQuarticSeed(
    const CyclicQuarticReduction& reduction, double phase = 0);
}  // namespace gpr::quantum
