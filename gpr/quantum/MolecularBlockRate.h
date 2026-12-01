// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include "gpr/quantum/GaussianTwistedRestriction.h"
#include "gpr/quantum/MolecularRingRate.h"
namespace gpr::quantum {
struct MolecularBlockFluctuations {
    double logVibrationalPartition{}, logRotationalInertiaDeterminant{},
        linkMassDisplacement{};
    double phaseRayleigh{}, phaseEquationResidual{};
    gaussian::TwistedRestrictedResult determinant;
};
// Block Gaussian elimination preserves the same primitive ring measure while
// projecting the explicit time tangent instead of deleting a spectral mode.
// It stores O(N d^2) link data; no full nodal Hessian or eigenspectrum is
// built.
inline MolecularBlockFluctuations molecularBlockFluctuations(
    const std::vector<Eigen::VectorXd>& positions,
    const Eigen::VectorXd& masses,
    const std::vector<Eigen::MatrixXd>& physicalHessians, double beta,
    double hbar = 1)
{
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    const std::size_t n = positions.size();
    const Eigen::Index d = masses.size(), nd = n * d;
    if (n < 4 || n % 2 || d < 9 || d % 3 || physicalHessians.size() != n ||
        !(beta > 0) || !std::isfinite(beta) || !(hbar > 0) ||
        !std::isfinite(hbar) || !masses.allFinite() ||
        !(masses.array() > 0).all())
        throw std::invalid_argument(
            "Matching molecular block ring and positive finite units required");
    const double h = beta * hbar / n;
    if (!(h > 0) || !std::isfinite(h))
        throw std::invalid_argument(
            "Resolved positive molecular link duration required");
    const V roots = masses.array().sqrt(), inverse = roots.cwiseInverse();
    V stacked(nd), stackMass(nd), phase(nd);
    std::vector<M> curvatures;
    double bn = 0;
    for (std::size_t j = 0; j < n; ++j) {
        if (positions[j].size() != d || !positions[j].allFinite() ||
            physicalHessians[j].rows() != d ||
            physicalHessians[j].cols() != d || !physicalHessians[j].allFinite())
            throw std::invalid_argument(
                "Finite matching molecular block nodes required");
        if ((physicalHessians[j] - physicalHessians[j].transpose()).norm() >
            1e-8 * std::max(1., physicalHessians[j].norm()))
            throw std::invalid_argument(
                "Symmetric physical block Hessians required");
        stacked.segment(j * d, d) = positions[j];
        stackMass.segment(j * d, d) = masses;
        curvatures.push_back(inverse.asDiagonal() * physicalHessians[j] *
                             inverse.asDiagonal());
    }
    for (std::size_t j = 0; j < n; ++j) {
        const auto next = (j + 1) % n, previous = (j + n - 1) % n;
        phase.segment(j * d, d) =
            roots.cwiseProduct(positions[next] - positions[previous]);
        bn += roots.cwiseProduct(positions[next] - positions[j]).squaredNorm();
    }
    const M rigid = molecularRigidModes(stacked, stackMass);
    if (rigid.cols() != 6 || !(bn > 0) || !std::isfinite(bn))
        throw std::domain_error(
            "Noncollapsed nonlinear molecular block ring required");
    for (int repeat = 0; repeat < 2; ++repeat)
        phase -= rigid * (rigid.transpose() * phase);
    if (!(phase.norm() > 0))
        throw std::domain_error(
            "Resolved molecular block time tangent required");
    phase.normalize();
    M normals(nd, 7);
    normals.leftCols(6) = rigid;
    normals.col(6) = phase;
    std::vector<gaussian::Segment> links;
    V response(nd);
    for (std::size_t j = 0; j < n; ++j) {
        const auto next = (j + 1) % n, previous = (j + n - 1) % n;
        gaussian::Segment link;
        link.A = M::Identity(d, d) / h + .5 * h * curvatures[j];
        link.rightA = M::Identity(d, d) / h + .5 * h * curvatures[next];
        link.L = M::Identity(d, d) / h;
        link.duration = h;
        link.logDetL = -d * std::log(h);
        links.push_back(std::move(link));
        response.segment(j * d, d) =
            curvatures[j] * phase.segment(j * d, d) +
            (2 * phase.segment(j * d, d) - phase.segment(previous * d, d) -
             phase.segment(next * d, d)) /
                (h * h);
    }
    MolecularBlockFluctuations result;
    result.determinant =
        gaussian::restrictedTraceDeterminant(links, M::Identity(d, d), normals);
    if (!result.determinant.logAbsNormalizedDet ||
        result.determinant.inertia.negative != 1 ||
        result.determinant.inertia.zero || result.determinant.codimension != 7)
        throw std::domain_error(
            "Resolved one-index molecular block determinant required");
    result.logVibrationalPartition =
        -.5 * (*result.determinant.logAbsNormalizedDet) + 3.5 * std::log(h) +
        7 * std::log(double(n)) +
        .5 * std::log(2 * std::numbers::pi * bn * n / (beta * hbar * hbar));
    result.logRotationalInertiaDeterminant =
        molecularLogInertiaDeterminant(stacked, stackMass, double(n));
    result.linkMassDisplacement = bn;
    result.phaseRayleigh = phase.dot(response);
    result.phaseEquationResidual = response.norm();
    return result;
}
inline double molecularBlockLogTunnelingFactor(
    const MolecularBlockFluctuations& ring,
    const Eigen::VectorXd& saddleCurvatures, double saddleLogInertia,
    double actionRelativeToSaddleOverHbar, double beta, double hbar = 1)
{
    if (!std::isfinite(saddleLogInertia) ||
        !std::isfinite(actionRelativeToSaddleOverHbar))
        throw std::invalid_argument(
            "Finite matched molecular TST reference required");
    return .5 * (ring.logRotationalInertiaDeterminant - saddleLogInertia) +
           ring.logVibrationalPartition -
           molecularLogTstVibrationalPartition(saddleCurvatures, beta, hbar) -
           actionRelativeToSaddleOverHbar;
}
inline double molecularBlockLogUnimolecularRate(
    const MolecularBlockFluctuations& ring,
    const Eigen::VectorXd& reactantCurvatures, double reactantLogInertia,
    double actionRelativeToReactantOverHbar, std::size_t nodes, double beta,
    double hbar = 1, double symmetryFactor = 1)
{
    if (nodes < 4 || ring.determinant.inertia.negative != 1 ||
        ring.determinant.inertia.zero || ring.determinant.codimension != 7 ||
        ring.determinant.dimension !=
            static_cast<Eigen::Index>(nodes * (reactantCurvatures.size() + 6) -
                                      7) ||
        !std::isfinite(reactantLogInertia) ||
        !std::isfinite(actionRelativeToReactantOverHbar) ||
        !(symmetryFactor > 0) || !std::isfinite(symmetryFactor))
        throw std::invalid_argument(
            "Matched molecular block reactant and channel required");
    return std::log(symmetryFactor) -
           std::log(2 * std::numbers::pi * beta * hbar) +
           .5 * (ring.logRotationalInertiaDeterminant - reactantLogInertia) +
           ring.logVibrationalPartition -
           molecularLogHarmonicRingPartition(reactantCurvatures, nodes, beta,
                                             hbar) -
           actionRelativeToReactantOverHbar;
}
}  // namespace gpr::quantum
