// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Eigenvalues>
#include <limits>
#include <numbers>

#include "MolecularGeometry.h"
#include "gpr/linalg/SafeMath.h"
namespace gpr::quantum {
struct MolecularRingFluctuations {
    double logVibrationalPartition{}, logRotationalInertiaDeterminant{};
    double linkMassDisplacement{}, phaseOverlap{}, phaseEigenvalue{},
        phaseRelativeCurvature{};
    Eigen::VectorXd eigenvalues;
    std::size_t phaseIndex{}, negativeModes{}, rigidModes{};
};
inline double molecularLogInertiaDeterminant(const Eigen::VectorXd& positions,
                                             const Eigen::VectorXd& masses,
                                             double copies = 1)
{
    if (positions.size() != masses.size() || positions.size() % 3 ||
        !(copies > 0) || !positions.allFinite() || !masses.allFinite() ||
        !(masses.array() > 0).all())
        throw std::invalid_argument("Finite molecular inertia inputs required");
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    double total = 0;
    for (Eigen::Index a = 0; a < positions.size() / 3; ++a) {
        center += masses[3 * a] * positions.segment<3>(3 * a);
        total += masses[3 * a];
    }
    center /= total;
    Eigen::Matrix3d inertia = Eigen::Matrix3d::Zero();
    for (Eigen::Index a = 0; a < positions.size() / 3; ++a) {
        const Eigen::Vector3d r = positions.segment<3>(3 * a) - center;
        inertia +=
            (masses[3 * a] / copies) *
            (r.squaredNorm() * Eigen::Matrix3d::Identity() - r * r.transpose());
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(inertia);
    if (eig.info() != Eigen::Success || !(eig.eigenvalues().array() > 0).all())
        throw std::domain_error(
            "Nonlinear molecular rotational inertia required");
    return eig.eigenvalues().array().log().sum();
}
// Uniform primitive ring-polymer fluctuations in the full Cartesian mass
// measure. Global translations/rotations and one time-translation eigenmode
// are removed explicitly; the single physical negative mode uses the magnitude
// of its eigenvalue.
// This evaluates a supplied ring, not its stationarity or a continuum limit.
inline MolecularRingFluctuations molecularRingFluctuations(
    const std::vector<Eigen::VectorXd>& positions,
    const Eigen::VectorXd& masses,
    const std::vector<Eigen::MatrixXd>& physicalHessians, double beta,
    double hbar = 1)
{
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    const auto n = positions.size();
    const Eigen::Index d = masses.size(), nd = n * d;
    if (n < 4 || n % 2 || physicalHessians.size() != n || d < 9 || d % 3 ||
        !(beta > 0) || !std::isfinite(beta) || !(hbar > 0) ||
        !std::isfinite(hbar) || !masses.allFinite() ||
        !(masses.array() > 0).all())
        throw std::invalid_argument(
            "Even molecular ring, physical Hessians and finite positive units "
            "required");
    const double betaN = beta / n, spring = 1 / std::pow(betaN * hbar, 2);
    const V roots = masses.array().sqrt();
    const V inverse = roots.cwiseInverse();
    M h = M::Zero(nd, nd);
    V stacked(nd), stackMass(nd), phase(nd);
    double bn = 0;
    for (std::size_t j = 0; j < n; ++j) {
        if (positions[j].size() != d || !positions[j].allFinite() ||
            physicalHessians[j].rows() != d ||
            physicalHessians[j].cols() != d || !physicalHessians[j].allFinite())
            throw std::invalid_argument(
                "Matching finite molecular ring nodes required");
        if ((physicalHessians[j] - physicalHessians[j].transpose()).norm() >
            1e-8 * std::max(1., physicalHessians[j].norm()))
            throw std::invalid_argument(
                "Symmetric physical ring Hessians required");
    }
    for (std::size_t j = 0; j < n; ++j) {
        const auto next = (j + 1) % n, previous = (j + n - 1) % n;
        h.block(j * d, j * d, d, d) =
            inverse.asDiagonal() * physicalHessians[j] * inverse.asDiagonal() +
            2 * spring * M::Identity(d, d);
        h.block(j * d, next * d, d, d) -= spring * M::Identity(d, d);
        h.block(next * d, j * d, d, d) -= spring * M::Identity(d, d);
        stacked.segment(j * d, d) = positions[j];
        stackMass.segment(j * d, d) = masses;
        phase.segment(j * d, d) =
            roots.cwiseProduct(positions[next] - positions[previous]);
        bn += roots.cwiseProduct(positions[next] - positions[j]).squaredNorm();
    }
    const M internal = molecularInternalBasis(stacked, stackMass);
    const auto rigid = nd - internal.cols();
    if (rigid != 6 || !(bn > 0) || !std::isfinite(bn))
        throw std::domain_error(
            "Noncollapsed nonlinear molecular ring required");
    V tangent = internal.transpose() * phase;
    if (!(tangent.norm() > 0))
        throw std::domain_error("Resolved molecular phase tangent required");
    tangent.normalize();
    Eigen::SelfAdjointEigenSolver<M> eig(
        M(internal.transpose() * h * internal));
    if (eig.info() != Eigen::Success)
        throw std::runtime_error(
            "Molecular ring fluctuation eigensolve failed");
    MolecularRingFluctuations result;
    result.eigenvalues = eig.eigenvalues();
    result.rigidModes = rigid;
    result.linkMassDisplacement = bn;
    const V overlaps = (eig.eigenvectors().transpose() * tangent).cwiseAbs();
    Eigen::Index phaseIndex;
    result.phaseOverlap = overlaps.maxCoeff(&phaseIndex);
    result.phaseIndex = phaseIndex;
    result.phaseEigenvalue = eig.eigenvalues()[phaseIndex];
    if (result.phaseOverlap < .9)
        throw std::domain_error("No isolated molecular time-translation mode");
    double closest = std::numeric_limits<double>::infinity(), logPartition = 0;
    for (Eigen::Index k = 0; k < eig.eigenvalues().size(); ++k)
        if (k != phaseIndex) {
            const double value = eig.eigenvalues()[k];
            if (std::abs(value) < 1e-14)
                throw std::domain_error(
                    "Unresolved nonphase molecular fluctuation");
            closest = std::min(closest, std::abs(value));
            if (value < 0) ++result.negativeModes;
            logPartition -= std::log(betaN * hbar * std::sqrt(std::abs(value)));
        }
    if (result.negativeModes != 1)
        throw std::domain_error(
            "Molecular instanton must have exactly one nonphase negative "
            "direction");
    result.phaseRelativeCurvature = std::abs(result.phaseEigenvalue) / closest;
    result.logVibrationalPartition =
        logPartition + (rigid + 1) * std::log(double(n)) +
        .5 * std::log(2 * std::numbers::pi * bn * n / (beta * hbar * hbar));
    result.logRotationalInertiaDeterminant =
        molecularLogInertiaDeterminant(stacked, stackMass, double(n));
    return result;
}
inline double molecularLogTstVibrationalPartition(
    const Eigen::VectorXd& eigenvalues, double beta, double hbar = 1)
{
    if (eigenvalues.size() < 2 || !eigenvalues.allFinite() ||
        (eigenvalues.array() < 0).count() != 1 || !(beta > 0) ||
        !std::isfinite(beta) || !(hbar > 0) || !std::isfinite(hbar))
        throw std::invalid_argument(
            "Index-one molecular TST eigenvalues and finite positive units "
            "required");
    double value = 0;
    for (double curvature: eigenvalues)
        if (curvature >= 0) {
            if (!(curvature > 0))
                throw std::domain_error("Unresolved molecular TST vibration");
            const double x = .5 * beta * hbar * std::sqrt(curvature);
            value -= x + gpr::safemath::machlerLog1mexp(2.0 * x);
        }
    return value;
}
// Exact finite-N product of the primitive harmonic reactant frequencies.
// Positive curvatures exclude the global rigid modes of the molecule.
inline double molecularLogHarmonicRingPartition(
    const Eigen::VectorXd& curvatures, std::size_t nodes, double beta,
    double hbar = 1)
{
    if (nodes < 4 || curvatures.size() == 0 || !curvatures.allFinite() ||
        !(curvatures.array() > 0).all() || !(beta > 0) ||
        !std::isfinite(beta) || !(hbar > 0) || !std::isfinite(hbar))
        throw std::invalid_argument(
            "Positive molecular reactant curvature and finite ring units "
            "required");
    double value = 0;
    for (double curvature: curvatures) {
        const double x = nodes * std::asinh(beta * hbar * std::sqrt(curvature) /
                                            (2 * nodes));
        value -= x + gpr::safemath::machlerLog1mexp(2.0 * x);
    }
    return value;
}
// Matched molecular ImF rate in inverse units of beta*hbar. The supplied
// action uses this reactant's energy zero and the same primitive ring measure.
// The caller supplies the reaction-channel multiplicity explicitly.
inline double molecularLogUnimolecularRate(
    const MolecularRingFluctuations& ring,
    const Eigen::VectorXd& reactantInternalCurvatures,
    double reactantLogInertiaDeterminant,
    double actionRelativeToReactantOverHbar, std::size_t nodes, double beta,
    double hbar = 1, double symmetryFactor = 1)
{
    if (nodes < 4 || ring.negativeModes != 1 || ring.rigidModes != 6 ||
        ring.eigenvalues.size() !=
            static_cast<Eigen::Index>(
                nodes * (reactantInternalCurvatures.size() + 6) - 6) ||
        !std::isfinite(reactantLogInertiaDeterminant) ||
        !std::isfinite(actionRelativeToReactantOverHbar) ||
        !(symmetryFactor > 0) || !std::isfinite(symmetryFactor))
        throw std::invalid_argument(
            "Matched nonlinear molecular ring, reactant and symmetry "
            "convention required");
    const double logReactant = molecularLogHarmonicRingPartition(
        reactantInternalCurvatures, nodes, beta, hbar);
    return std::log(symmetryFactor) -
           std::log(2 * std::numbers::pi * beta * hbar) +
           .5 * (ring.logRotationalInertiaDeterminant -
                 reactantLogInertiaDeterminant) +
           ring.logVibrationalPartition - logReactant -
           actionRelativeToReactantOverHbar;
}
// TST and instanton share the same reaction channel and symmetry convention.
// The action is relative to this same native saddle, in units of hbar.
inline double molecularLogTunnelingFactor(
    const MolecularRingFluctuations& ring,
    const Eigen::VectorXd& saddleInternalEigenvalues,
    double saddleLogInertiaDeterminant, double actionRelativeToSaddleOverHbar,
    double beta, double hbar = 1)
{
    if (saddleInternalEigenvalues.size() < 2 ||
        !saddleInternalEigenvalues.allFinite() ||
        (saddleInternalEigenvalues.array() < 0).count() != 1 ||
        !std::isfinite(saddleLogInertiaDeterminant) ||
        !std::isfinite(actionRelativeToSaddleOverHbar) || !(beta > 0) ||
        !(hbar > 0))
        throw std::invalid_argument(
            "Matched index-one molecular TST reference required");
    const double logTst = molecularLogTstVibrationalPartition(
        saddleInternalEigenvalues, beta, hbar);
    return .5 * (ring.logRotationalInertiaDeterminant -
                 saddleLogInertiaDeterminant) +
           ring.logVibrationalPartition - logTst -
           actionRelativeToSaddleOverHbar;
}
}  // namespace gpr::quantum
