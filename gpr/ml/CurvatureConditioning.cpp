// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "CurvatureConditioning.h"

#include <cmath>
#include <stdexcept>
#include <utility>

#include "../auxiliary/InverseDistanceDescriptor.h"

namespace gpr {
namespace {

Eigen::VectorXd featureLengthScales(const SexpatCF& kernel)
{
    const auto& conf = kernel.getConfInfo();
    const double far_radius = kernel.farFieldRadius();
    const std::vector<int> pairtypes =
        InverseDistanceDescriptor::featurePairtypes(conf, far_radius);
    const auto& lengths = kernel.getLengthScaleRef();
    const Eigen::Index n_pt = lengths.size();
    Eigen::VectorXd l_feat(static_cast<Eigen::Index>(pairtypes.size()));
    for (std::size_t k = 0; k < pairtypes.size(); ++k) {
        const int pt = pairtypes[k];
        double l = 1.0;
        if (n_pt == 1) {
            l = lengths.data()[0];
        } else if (pt >= 0 && pt < n_pt) {
            l = lengths.data()[pt];
        } else {
            throw std::invalid_argument(
                "curvature operator lengthscale missing for feature pairtype");
        }
        if (!(l > 0.0) || !std::isfinite(l))
            throw std::invalid_argument(
                "curvature operator lengthscale must be positive and finite");
        l_feat(static_cast<Eigen::Index>(k)) = l;
    }
    return l_feat;
}

Eigen::VectorXd applyG2Vec(const Eigen::VectorXd& r, double k,
                           const Eigen::VectorXd& u)
{
    const double ru = r.dot(u);
    return k * (-2.0 * u + (4.0 * ru) * r);
}

Eigen::VectorXd applyG3Vec(const Eigen::VectorXd& r, double k,
                           const Eigen::VectorXd& d, const Eigen::VectorXd& u)
{
    const double rd = r.dot(d);
    const double ru = r.dot(u);
    const double du = d.dot(u);
    return k *
           ((4.0 * rd) * u + (4.0 * ru) * d + (4.0 * du - 8.0 * rd * ru) * r);
}

Eigen::VectorXd applyG4Vec(const Eigen::VectorXd& r, double k,
                           const Eigen::VectorXd& d1, const Eigen::VectorXd& d2,
                           const Eigen::VectorXd& u)
{
    const double rd1 = r.dot(d1);
    const double rd2 = r.dot(d2);
    const double d12 = d1.dot(d2);
    const double ru = r.dot(u);
    const double d1u = d1.dot(u);
    const double d2u = d2.dot(u);
    return k * ((4.0 * d12 - 8.0 * rd1 * rd2) * u +
                (4.0 * d2u - 8.0 * rd2 * ru) * d1 +
                (4.0 * d1u - 8.0 * rd1 * ru) * d2 +
                (-8.0 * rd2 * d1u - 8.0 * rd1 * d2u +
                 (16.0 * rd1 * rd2 - 8.0 * d12) * ru) *
                    r);
}

Eigen::MatrixXd bilinearG2(const Eigen::MatrixXd& L, const Eigen::MatrixXd& R,
                           const Eigen::VectorXd& r, double k)
{
    const Eigen::VectorXd lr = L.transpose() * r;
    const Eigen::VectorXd rr = R.transpose() * r;
    Eigen::MatrixXd out = (-2.0 * k) * (L.transpose() * R);
    out.noalias() += (4.0 * k) * (lr * rr.transpose());
    return out;
}

Eigen::MatrixXd bilinearG3(const Eigen::MatrixXd& L, const Eigen::MatrixXd& R,
                           const Eigen::VectorXd& r, double k,
                           const Eigen::VectorXd& d)
{
    const double rd = r.dot(d);
    const Eigen::VectorXd lr = L.transpose() * r;
    const Eigen::VectorXd rr = R.transpose() * r;
    const Eigen::VectorXd ld = L.transpose() * d;
    const Eigen::VectorXd rd_R = R.transpose() * d;
    Eigen::MatrixXd out = (4.0 * k * rd) * (L.transpose() * R);
    out.noalias() += (4.0 * k) * (ld * rr.transpose() + lr * rd_R.transpose());
    out.noalias() -= (8.0 * k * rd) * (lr * rr.transpose());
    return out;
}

Eigen::MatrixXd bilinearG4(const Eigen::MatrixXd& L, const Eigen::MatrixXd& R,
                           const Eigen::VectorXd& r, double k,
                           const Eigen::VectorXd& d1, const Eigen::VectorXd& d2)
{
    const double rd1 = r.dot(d1);
    const double rd2 = r.dot(d2);
    const double d12 = d1.dot(d2);
    const Eigen::VectorXd lr = L.transpose() * r;
    const Eigen::VectorXd rr = R.transpose() * r;
    const Eigen::VectorXd ld1 = L.transpose() * d1;
    const Eigen::VectorXd rd1_R = R.transpose() * d1;
    const Eigen::VectorXd ld2 = L.transpose() * d2;
    const Eigen::VectorXd rd2_R = R.transpose() * d2;
    Eigen::MatrixXd out =
        (k * (4.0 * d12 - 8.0 * rd1 * rd2)) * (L.transpose() * R);
    out.noalias() +=
        (4.0 * k) * (ld1 * rd2_R.transpose() + ld2 * rd1_R.transpose());
    out.noalias() -=
        (8.0 * k * rd2) * (ld1 * rr.transpose() + lr * rd1_R.transpose());
    out.noalias() -=
        (8.0 * k * rd1) * (ld2 * rr.transpose() + lr * rd2_R.transpose());
    out.noalias() +=
        (k * (16.0 * rd1 * rd2 - 8.0 * d12)) * (lr * rr.transpose());
    return out;
}

Eigen::Index totalChannels(const std::vector<CurvatureObservationKind>& kinds,
                           Eigen::Index dof)
{
    Eigen::Index total = 0;
    for (const auto kind: kinds)
        total += (kind == CurvatureObservationKind::ScalarCurvature) ? 1 : dof;
    return total;
}

}  // namespace

CurvatureObservation CurvatureObservation::fromHvp(
    const Coord& R0, const Eigen::VectorXd& direction,
    const Eigen::VectorXd& hvp, double noise_variance)
{
    CurvatureObservation obs;
    obs.R = R0;
    obs.direction = direction;
    obs.kind = CurvatureObservationKind::HvpVector;
    obs.value = hvp;
    obs.noise_variance = noise_variance;
    return obs;
}

CurvatureObservation CurvatureObservation::fromDimerRotationHvp(
    const Coord& R0, const Eigen::VectorXd& direction,
    const Eigen::VectorXd& grad0, const Eigen::VectorXd& grad1,
    double separation, double noise_variance)
{
    if (!(separation > 0.0) || !std::isfinite(separation))
        throw std::invalid_argument(
            "dimer separation must be positive and finite");
    if (grad0.size() != direction.size() || grad1.size() != direction.size())
        throw std::invalid_argument(
            "dimer rotation gradients must match direction dimension");
    return fromHvp(R0, direction, (grad1 - grad0) / separation, noise_variance);
}

CurvatureObservation CurvatureObservation::fromDirectionalCurvature(
    const Coord& R0, const Eigen::VectorXd& direction, double curvature,
    double noise_variance)
{
    CurvatureObservation obs;
    obs.R = R0;
    obs.direction = direction;
    obs.kind = CurvatureObservationKind::ScalarCurvature;
    obs.value = Eigen::VectorXd::Constant(1, curvature);
    obs.noise_variance = noise_variance;
    return obs;
}

DescriptorJet evaluateSexpatDescriptorJet(const Coord& R,
                                          const Eigen::VectorXd* direction,
                                          const SexpatCF& kernel)
{
    if (R.rows() != 1 || R.cols() <= 0 || !R.allFinite())
        throw std::invalid_argument(
            "descriptor jet requires one finite geometry row");
    const auto& conf = kernel.getConfInfo();
    const double far_radius = kernel.farFieldRadius();
    const Eigen::VectorXd l_feat = featureLengthScales(kernel);

    DescriptorJet jet;
    EigenMatrix J_raw;
    if (direction != nullptr) {
        if (direction->size() != R.cols() || !direction->allFinite())
            throw std::invalid_argument(
                "descriptor jet direction has invalid dimension or values");
        EigenMatrix Jv_raw;
        InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
            R, conf, *direction, jet.q, J_raw, Jv_raw, far_radius);
        jet.J = std::move(J_raw);
        jet.Jv = std::move(Jv_raw);
        for (Eigen::Index k = 0; k < l_feat.size(); ++k) {
            const double inv_l = 1.0 / l_feat(k);
            jet.q(k) *= inv_l;
            jet.J.row(k) *= inv_l;
            jet.Jv.row(k) *= inv_l;
        }
        jet.p.noalias() = jet.J * (*direction);
        jet.s.noalias() = jet.Jv * (*direction);
    } else {
        InverseDistanceDescriptor::computeWithJacobian(R, conf, jet.q, J_raw,
                                                       far_radius);
        jet.J = std::move(J_raw);
        for (Eigen::Index k = 0; k < l_feat.size(); ++k) {
            const double inv_l = 1.0 / l_feat(k);
            jet.q(k) *= inv_l;
            jet.J.row(k) *= inv_l;
        }
    }
    return jet;
}

double covEnergyCurvature(const DescriptorJet& left, const DescriptorJet& right,
                          double sf2)
{
    const Eigen::VectorXd r = left.q - right.q;
    const double k = sf2 * std::exp(-r.squaredNorm());
    const Eigen::VectorXd g1 = (-2.0 * k) * r;
    const Eigen::VectorXd g2_py = applyG2Vec(r, k, right.p);
    return right.p.dot(g2_py) - g1.dot(right.s);
}

Eigen::VectorXd covGradientCurvature(const DescriptorJet& left,
                                     const DescriptorJet& right, double sf2)
{
    const Eigen::VectorXd r = left.q - right.q;
    const double k = sf2 * std::exp(-r.squaredNorm());
    const Eigen::VectorXd g3_py_py = applyG3Vec(r, k, right.p, right.p);
    const Eigen::VectorXd g2_sy = applyG2Vec(r, k, right.s);
    return left.J.transpose() * (g3_py_py - g2_sy);
}

double covCurvatureCurvature(const DescriptorJet& left,
                             const DescriptorJet& right, double sf2)
{
    const Eigen::VectorXd r = left.q - right.q;
    const double k = sf2 * std::exp(-r.squaredNorm());
    const Eigen::VectorXd g4_py = applyG4Vec(r, k, left.p, right.p, right.p);
    const Eigen::VectorXd g3_px_sy = applyG3Vec(r, k, left.p, right.s);
    const Eigen::VectorXd g3_py_py = applyG3Vec(r, k, right.p, right.p);
    const Eigen::VectorXd g2_sy = applyG2Vec(r, k, right.s);
    return left.p.dot(g4_py - g3_px_sy) + left.s.dot(g3_py_py - g2_sy);
}

Eigen::RowVectorXd covEnergyHvp(const DescriptorJet& left,
                                const DescriptorJet& right, double sf2)
{
    const Eigen::VectorXd r = left.q - right.q;
    const double k = sf2 * std::exp(-r.squaredNorm());
    const Eigen::VectorXd g1 = (-2.0 * k) * r;
    const Eigen::VectorXd g2_py = applyG2Vec(r, k, right.p);
    return g2_py.transpose() * right.J - g1.transpose() * right.Jv;
}

Eigen::MatrixXd covGradientHvp(const DescriptorJet& left,
                               const DescriptorJet& right, double sf2)
{
    const Eigen::VectorXd r = left.q - right.q;
    const double k = sf2 * std::exp(-r.squaredNorm());
    return bilinearG3(left.J, right.J, r, k, right.p) -
           bilinearG2(left.J, right.Jv, r, k);
}

Eigen::MatrixXd covHvpHvp(const DescriptorJet& left, const DescriptorJet& right,
                          double sf2)
{
    const Eigen::VectorXd r = left.q - right.q;
    const double k = sf2 * std::exp(-r.squaredNorm());
    return bilinearG4(left.J, right.J, r, k, left.p, right.p) -
           bilinearG3(left.J, right.Jv, r, k, left.p) +
           bilinearG3(left.Jv, right.J, r, k, right.p) -
           bilinearG2(left.Jv, right.Jv, r, k);
}

Eigen::RowVectorXd covCurvatureHvp(const DescriptorJet& left,
                                   const DescriptorJet& right, double sf2)
{
    const Eigen::VectorXd r = left.q - right.q;
    const double k = sf2 * std::exp(-r.squaredNorm());
    const Eigen::VectorXd v1 = applyG4Vec(r, k, left.p, right.p, left.p) +
                               applyG3Vec(r, k, right.p, left.s);
    const Eigen::VectorXd v2 =
        applyG3Vec(r, k, left.p, left.p) + applyG2Vec(r, k, left.s);
    return v1.transpose() * right.J - v2.transpose() * right.Jv;
}

Eigen::MatrixXd assembleEgCurvatureCrossCovariance(
    const std::vector<DescriptorJet>& eg_jets,
    const std::vector<DescriptorJet>& obs_jets,
    const std::vector<CurvatureObservationKind>& obs_kinds, double sf2)
{
    if (obs_jets.size() != obs_kinds.size()) {
        throw std::invalid_argument(
            "curvature observation jets and kinds must have equal lengths");
    }
    const Eigen::Index n_eg = static_cast<Eigen::Index>(eg_jets.size());
    if (n_eg == 0 || obs_jets.empty()) return {};
    const Eigen::Index dof = eg_jets.front().J.cols();
    const Eigen::Index total_cols = totalChannels(obs_kinds, dof);
    Eigen::MatrixXd K(n_eg * (dof + 1), total_cols);

    Eigen::Index col_offset = 0;
    for (std::size_t j = 0; j < obs_jets.size(); ++j) {
        const auto& obs_jet = obs_jets[j];
        if (obs_kinds[j] == CurvatureObservationKind::ScalarCurvature) {
            for (Eigen::Index i = 0; i < n_eg; ++i) {
                const auto& eg_jet = eg_jets[static_cast<std::size_t>(i)];
                K(i, col_offset) = covEnergyCurvature(eg_jet, obs_jet, sf2);
                const Eigen::VectorXd g_col =
                    covGradientCurvature(eg_jet, obs_jet, sf2);
                for (Eigen::Index d = 0; d < dof; ++d)
                    K((d + 1) * n_eg + i, col_offset) = g_col(d);
            }
            col_offset += 1;
        } else {
            for (Eigen::Index i = 0; i < n_eg; ++i) {
                const auto& eg_jet = eg_jets[static_cast<std::size_t>(i)];
                K.block(i, col_offset, 1, dof) =
                    covEnergyHvp(eg_jet, obs_jet, sf2);
                const Eigen::MatrixXd g_block =
                    covGradientHvp(eg_jet, obs_jet, sf2);
                for (Eigen::Index d = 0; d < dof; ++d)
                    K.block((d + 1) * n_eg + i, col_offset, 1, dof) =
                        g_block.row(d);
            }
            col_offset += dof;
        }
    }
    return K;
}

Eigen::MatrixXd assembleEgCurvatureCrossCovariance(
    const Coord& X_eg, const std::vector<CurvatureObservation>& observations,
    const SexpatCF& kernel)
{
    if (X_eg.rows() == 0 || observations.empty()) return {};
    std::vector<DescriptorJet> eg_jets;
    eg_jets.reserve(static_cast<std::size_t>(X_eg.rows()));
    for (Eigen::Index i = 0; i < X_eg.rows(); ++i)
        eg_jets.push_back(
            evaluateSexpatDescriptorJet(X_eg.row(i), nullptr, kernel));
    std::vector<DescriptorJet> obs_jets;
    std::vector<CurvatureObservationKind> obs_kinds;
    obs_jets.reserve(observations.size());
    obs_kinds.reserve(observations.size());
    for (const auto& obs: observations) {
        obs_jets.push_back(
            evaluateSexpatDescriptorJet(obs.R, &obs.direction, kernel));
        obs_kinds.push_back(obs.kind);
    }
    return assembleEgCurvatureCrossCovariance(eg_jets, obs_jets, obs_kinds,
                                              kernel.getMagnSigma2());
}

Eigen::MatrixXd assembleCurvatureCovariance(
    const std::vector<DescriptorJet>& left_jets,
    const std::vector<CurvatureObservationKind>& left_kinds,
    const std::vector<DescriptorJet>& right_jets,
    const std::vector<CurvatureObservationKind>& right_kinds, double sf2)
{
    if (left_jets.size() != left_kinds.size() ||
        right_jets.size() != right_kinds.size()) {
        throw std::invalid_argument(
            "curvature observation jets and kinds must have equal lengths");
    }
    if (left_jets.empty() || right_jets.empty()) return {};
    const Eigen::Index dof = left_jets.front().J.cols();
    const Eigen::Index rows = totalChannels(left_kinds, dof);
    const Eigen::Index cols = totalChannels(right_kinds, dof);
    Eigen::MatrixXd K(rows, cols);

    Eigen::Index row_offset = 0;
    for (std::size_t i = 0; i < left_jets.size(); ++i) {
        const Eigen::Index r_size =
            left_kinds[i] == CurvatureObservationKind::ScalarCurvature ? 1
                                                                       : dof;
        Eigen::Index col_offset = 0;
        for (std::size_t j = 0; j < right_jets.size(); ++j) {
            const Eigen::Index c_size =
                right_kinds[j] == CurvatureObservationKind::ScalarCurvature
                    ? 1
                    : dof;
            if (left_kinds[i] == CurvatureObservationKind::ScalarCurvature &&
                right_kinds[j] == CurvatureObservationKind::ScalarCurvature) {
                K(row_offset, col_offset) =
                    covCurvatureCurvature(left_jets[i], right_jets[j], sf2);
            } else if (left_kinds[i] ==
                       CurvatureObservationKind::ScalarCurvature) {
                K.block(row_offset, col_offset, 1, dof) =
                    covCurvatureHvp(left_jets[i], right_jets[j], sf2);
            } else if (right_kinds[j] ==
                       CurvatureObservationKind::ScalarCurvature) {
                // Symmetry: Cov(H_left, C_right) = Cov(C_right, H_left)^T.
                K.block(row_offset, col_offset, dof, 1) =
                    covCurvatureHvp(right_jets[j], left_jets[i], sf2)
                        .transpose();
            } else {
                K.block(row_offset, col_offset, dof, dof) =
                    covHvpHvp(left_jets[i], right_jets[j], sf2);
            }
            col_offset += c_size;
        }
        row_offset += r_size;
    }
    return K;
}

Eigen::MatrixXd assembleCurvatureCovariance(
    const std::vector<CurvatureObservation>& left_obs,
    const std::vector<CurvatureObservation>& right_obs, const SexpatCF& kernel)
{
    if (left_obs.empty() || right_obs.empty()) return {};
    std::vector<DescriptorJet> left_jets, right_jets;
    std::vector<CurvatureObservationKind> left_kinds, right_kinds;
    left_jets.reserve(left_obs.size());
    left_kinds.reserve(left_obs.size());
    for (const auto& obs: left_obs) {
        left_jets.push_back(
            evaluateSexpatDescriptorJet(obs.R, &obs.direction, kernel));
        left_kinds.push_back(obs.kind);
    }
    right_jets.reserve(right_obs.size());
    right_kinds.reserve(right_obs.size());
    for (const auto& obs: right_obs) {
        right_jets.push_back(
            evaluateSexpatDescriptorJet(obs.R, &obs.direction, kernel));
        right_kinds.push_back(obs.kind);
    }
    return assembleCurvatureCovariance(left_jets, left_kinds, right_jets,
                                       right_kinds, kernel.getMagnSigma2());
}

}  // namespace gpr
