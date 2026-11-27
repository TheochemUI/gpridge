// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "InverseDistanceDescriptor.h"

#include <cmath>
#include <map>

#include "MinImage.h"
#include "PairCutoff.h"

namespace gpr {

namespace {

bool is_active_pairtype(const AtomsConfiguration& conf_info, Index_t pt)
{
    // Index_t is unsigned: `pt < 0` never fires, and EMPTY (-1) arrives as
    // UINT32_MAX, which the equality catches. The n_pt > 0 qualifier meant a
    // configuration with no registered pairtypes accepted every pt and left
    // the caller to index by it; with no pairtypes nothing is active, so say
    // so.
    if (pt == static_cast<Index_t>(EMPTY)) return false;
    if (pt >= conf_info.n_pt) return false;
    return true;
}

Index_t moving_pairtype(const AtomsConfiguration& conf_info, Eigen::Index i,
                        Eigen::Index j)
{
    return conf_info.pairtype(conf_info.atoms_mov.type(0, i),
                              conf_info.atoms_mov.type(0, j));
}

Index_t frozen_pairtype(const AtomsConfiguration& conf_info, Eigen::Index i_fro,
                        Eigen::Index j_mov)
{
    return conf_info.pairtype(conf_info.atoms_froz_active.type(0, i_fro),
                              conf_info.atoms_mov.type(0, j_mov));
}

void fillDenseCutoffDescriptor(const Coord& positions,
                               const AtomsConfiguration& configuration,
                               Eigen::VectorXd* values, EigenMatrix* jacobian,
                               EigenMatrix* hessian,
                               const Eigen::VectorXd* direction)
{
    if (positions.rows() != 1)
        throw std::invalid_argument("a descriptor requires one geometry row");
    const Eigen::Index moving = configuration.atoms_mov.type.size();
    const Eigen::Index size =
        InverseDistanceDescriptor::featureDimension(configuration);
    if (values) *values = Eigen::VectorXd::Zero(size);
    if (jacobian) *jacobian = EigenMatrix::Zero(size, 3 * moving);
    if (hessian) {
        if (!direction || direction->size() != 3 * moving ||
            !direction->allFinite())
            throw std::invalid_argument(
                "descriptor Hessian direction has incompatible dimensions");
        *hessian = EigenMatrix::Zero(size, 3 * moving);
    }
    const auto rows = cutoffPairFeatures(positions, configuration);
    std::map<std::pair<Eigen::Index, Eigen::Index>, const CutoffPairFeature*>
        pairs;
    for (const auto& pair: rows.front())
        pairs[{pair.first, pair.second}] = &pair;
    Eigen::Index index = 0;
    const auto append = [&](Eigen::Index first, Eigen::Index second) {
        const auto found = pairs.find({first, second});
        if (found != pairs.end()) {
            const auto& pair = *found->second;
            if (values) (*values)(index) = pair.value;
            if (jacobian) {
                jacobian->block<1, 3>(index, 3 * first) =
                    pair.gradient.transpose();
                if (second < moving)
                    jacobian->block<1, 3>(index, 3 * second) =
                        -pair.gradient.transpose();
            }
            if (hessian) {
                Eigen::Vector3d relative = direction->segment<3>(3 * first);
                if (second < moving)
                    relative -= direction->segment<3>(3 * second);
                const Eigen::RowVector3d derivative =
                    (pair.hessian * relative).transpose();
                hessian->block<1, 3>(index, 3 * first) = derivative;
                if (second < moving)
                    hessian->block<1, 3>(index, 3 * second) = -derivative;
            }
        }
        ++index;
    };
    // Dense callers retain the complete pair vocabulary; sparse assembly
    // never allocates rows for absent pairs.
    for (const auto& [first, second]:
         InverseDistanceDescriptor::featurePairs(configuration, 0.0))
        append(first, second);
}

void validateFarRadius(double far_radius)
{
    if (!std::isfinite(far_radius) || far_radius < 0.0)
        throw std::invalid_argument(
            "far-field radius must be finite and nonnegative");
}

void fillDenseFarFieldDescriptor(const Coord& positions,
                                 const AtomsConfiguration& configuration,
                                 double far_radius, Eigen::VectorXd* values,
                                 EigenMatrix* jacobian, EigenMatrix* hessian,
                                 const Eigen::VectorXd* direction)
{
    if (positions.rows() != 1)
        throw std::invalid_argument("a descriptor requires one geometry row");
    const Eigen::Index moving = configuration.atoms_mov.type.size();
    if (hessian && (!direction || direction->size() != 3 * moving ||
                    !direction->allFinite()))
        throw std::invalid_argument(
            "descriptor Hessian direction has incompatible dimensions");
    const auto rows = radialPairFeatures(positions, configuration, far_radius);
    const auto& features = rows.front();
    const Eigen::Index size = static_cast<Eigen::Index>(features.size());
    if (values) values->resize(size);
    if (jacobian) *jacobian = EigenMatrix::Zero(size, 3 * moving);
    if (hessian) *hessian = EigenMatrix::Zero(size, 3 * moving);
    for (Eigen::Index index = 0; index < size; ++index) {
        const auto& feature = features[static_cast<std::size_t>(index)];
        if (values) (*values)(index) = feature.value;
        if (jacobian) {
            jacobian->block<1, 3>(index, 3 * feature.first) =
                feature.gradient.transpose();
            if (feature.second < moving)
                jacobian->block<1, 3>(index, 3 * feature.second) =
                    -feature.gradient.transpose();
        }
        if (hessian) {
            Eigen::Vector3d relative = direction->segment<3>(3 * feature.first);
            if (feature.second < moving)
                relative -= direction->segment<3>(3 * feature.second);
            const Eigen::RowVector3d derivative =
                (feature.hessian * relative).transpose();
            hessian->block<1, 3>(index, 3 * feature.first) = derivative;
            if (feature.second < moving)
                hessian->block<1, 3>(index, 3 * feature.second) = -derivative;
        }
    }
}

}  // namespace

int InverseDistanceDescriptor::featureDimension(
    const AtomsConfiguration& configuration, double far_radius)
{
    return static_cast<int>(featurePairtypes(configuration, far_radius).size());
}

std::vector<int> InverseDistanceDescriptor::featurePairtypes(
    const AtomsConfiguration& configuration, double far_radius)
{
    validateFarRadius(far_radius);
    if (far_radius == 0.0) return featurePairtypes(configuration);
    if (configuration.atoms_mov.positions.rows() != 1)
        throw std::invalid_argument(
            "far-field descriptor requires one fixed reference geometry");
    const auto rows = radialPairFeatures(configuration.atoms_mov.positions,
                                         configuration, far_radius);
    std::vector<int> types;
    types.reserve(rows.front().size());
    for (const auto& feature: rows.front())
        types.push_back(static_cast<int>(feature.type));
    return types;
}

std::vector<std::pair<Eigen::Index, Eigen::Index>>
InverseDistanceDescriptor::featurePairs(const AtomsConfiguration& configuration,
                                        double far_radius)
{
    validateFarRadius(far_radius);
    std::vector<std::pair<Eigen::Index, Eigen::Index>> pairs;
    if (far_radius > 0.0) {
        if (configuration.atoms_mov.positions.rows() != 1)
            throw std::invalid_argument(
                "far-field descriptor requires one fixed reference geometry");
        const auto rows = radialPairFeatures(configuration.atoms_mov.positions,
                                             configuration, far_radius);
        pairs.reserve(rows.front().size());
        for (const auto& feature: rows.front())
            pairs.emplace_back(feature.first, feature.second);
        return pairs;
    }
    const Eigen::Index moving = configuration.atoms_mov.type.size();
    const Eigen::Index frozen = configuration.atoms_froz_active.type.size();
    for (Eigen::Index j = 0; j < moving; ++j)
        for (Eigen::Index i = j + 1; i < moving; ++i)
            if (is_active_pairtype(configuration,
                                   moving_pairtype(configuration, i, j)))
                pairs.emplace_back(j, i);
    for (Eigen::Index j = 0; j < moving; ++j)
        for (Eigen::Index i = 0; i < frozen; ++i)
            if (is_active_pairtype(configuration,
                                   frozen_pairtype(configuration, i, j)))
                pairs.emplace_back(j, moving + i);
    return pairs;
}

void InverseDistanceDescriptor::compute(const Coord& x,
                                        const AtomsConfiguration& configuration,
                                        Eigen::VectorXd& phi, double far_radius)
{
    validateFarRadius(far_radius);
    if (far_radius == 0.0) {
        compute(x, configuration, phi);
        return;
    }
    fillDenseFarFieldDescriptor(x, configuration, far_radius, &phi, nullptr,
                                nullptr, nullptr);
}

void InverseDistanceDescriptor::computeWithJacobian(
    const Coord& x, const AtomsConfiguration& configuration,
    Eigen::VectorXd& phi, EigenMatrix& J_phi, double far_radius)
{
    validateFarRadius(far_radius);
    if (far_radius == 0.0) {
        computeWithJacobian(x, configuration, phi, J_phi);
        return;
    }
    fillDenseFarFieldDescriptor(x, configuration, far_radius, &phi, &J_phi,
                                nullptr, nullptr);
}

void InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
    const Coord& x, const AtomsConfiguration& configuration,
    const Eigen::VectorXd& direction, Eigen::VectorXd& phi, EigenMatrix& J_phi,
    EigenMatrix& H_phi_direction, double far_radius)
{
    validateFarRadius(far_radius);
    if (far_radius == 0.0) {
        computeWithJacobianAndDirectionalHessian(x, configuration, direction,
                                                 phi, J_phi, H_phi_direction);
        return;
    }
    fillDenseFarFieldDescriptor(x, configuration, far_radius, &phi, &J_phi,
                                &H_phi_direction, &direction);
}

void InverseDistanceDescriptor::computeDirectionalHessian(
    const Coord& x, const AtomsConfiguration& configuration,
    const Eigen::VectorXd& direction, EigenMatrix& H_phi_direction,
    double far_radius)
{
    validateFarRadius(far_radius);
    if (far_radius == 0.0) {
        computeDirectionalHessian(x, configuration, direction, H_phi_direction);
        return;
    }
    fillDenseFarFieldDescriptor(x, configuration, far_radius, nullptr, nullptr,
                                &H_phi_direction, &direction);
}

void InverseDistanceDescriptor::computeDirectionalFeatures(
    const Coord& x, const AtomsConfiguration& configuration,
    const Eigen::VectorXd& direction, Eigen::VectorXd& phi,
    Eigen::VectorXd& rates, std::vector<int>& pairtypes)
{
    computeDirectionalFeatures(x, configuration, direction, phi, rates,
                               pairtypes, nullptr);
}

void InverseDistanceDescriptor::computeDirectionalFeatures(
    const Coord& x, const AtomsConfiguration& configuration,
    const Eigen::VectorXd& direction, Eigen::VectorXd& phi,
    Eigen::VectorXd& rates, std::vector<int>& pairtypes,
    Eigen::VectorXd* gradient_norms)
{
    if (x.rows() != 1 || direction.size() != x.cols() || !direction.allFinite())
        throw std::invalid_argument(
            "descriptor direction has incompatible dimensions");
    if (!(configuration.pair_cutoff > 0.0)) {
        EigenMatrix jacobian;
        computeWithJacobian(x, configuration, phi, jacobian);
        rates = jacobian * direction;
        if (gradient_norms) *gradient_norms = jacobian.rowwise().norm();
        pairtypes = featurePairtypes(configuration);
        return;
    }
    const auto rows = cutoffPairFeatures(x, configuration);
    const auto& pairs = rows.front();
    phi.resize(pairs.size());
    rates.resize(pairs.size());
    pairtypes.resize(pairs.size());
    if (gradient_norms) gradient_norms->resize(pairs.size());
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto& pair = pairs[i];
        Eigen::Vector3d relative = direction.segment<3>(3 * pair.first);
        if (pair.second < x.cols() / 3)
            relative -= direction.segment<3>(3 * pair.second);
        phi(i) = pair.value;
        rates(i) = pair.gradient.dot(relative);
        pairtypes[i] = static_cast<int>(pair.type);
        if (gradient_norms)
            (*gradient_norms)(i) =
                pair.gradient.norm() *
                (pair.second < x.cols() / 3 ? std::sqrt(2.0) : 1.0);
    }
}

bool InverseDistanceDescriptor::pairtypeMotionScales(
    const Coord& positions, const AtomsConfiguration& configuration,
    Eigen::VectorXd& scales)
{
    if (configuration.n_pt <= 0 || positions.rows() <= 0 ||
        positions.cols() <= 0)
        return false;
    scales = Eigen::VectorXd::Zero(configuration.n_pt);
    if (configuration.pair_cutoff > 0.0) {
        struct Moment {
            Eigen::Index count = 0;
            Eigen::Index type = 0;
            double mean = 0.0;
            double second = 0.0;
            void zeros(Eigen::Index amount)
            {
                if (amount == 0) return;
                const double ratio =
                    static_cast<double>(count) / (count + amount);
                second += mean * mean * ratio * amount;
                mean *= ratio;
                count += amount;
            }
            void append(double value)
            {
                const double delta = value - mean;
                mean += delta / ++count;
                second += delta * (value - mean);
            }
        };
        std::map<std::pair<Eigen::Index, Eigen::Index>, Moment> moments;
        const auto rows = cutoffPairFeatures(positions, configuration);
        for (Eigen::Index row = 0; row < positions.rows(); ++row) {
            for (const auto& pair: rows[row]) {
                auto& moment = moments[{pair.first, pair.second}];
                moment.type = pair.type;
                moment.zeros(row - moment.count);
                moment.append(pair.value);
            }
        }
        for (auto& [pair, moment]: moments) {
            moment.zeros(positions.rows() - moment.count);
            scales(moment.type) +=
                std::max(0.0, moment.second / positions.rows());
        }
    } else {
        const auto types = featurePairtypes(configuration);
        Eigen::VectorXd mean = Eigen::VectorXd::Zero(types.size());
        Eigen::VectorXd second = Eigen::VectorXd::Zero(types.size());
        Eigen::VectorXd phi;
        for (Eigen::Index row = 0; row < positions.rows(); ++row) {
            compute(positions.row(row), configuration, phi);
            if (phi.size() != mean.size() || !phi.allFinite()) {
                scales.resize(0);
                return false;
            }
            const Eigen::VectorXd delta = phi - mean;
            mean += delta / static_cast<double>(row + 1);
            second.array() += delta.array() * (phi - mean).array();
        }
        for (std::size_t i = 0; i < types.size(); ++i)
            scales(types[i]) += std::max(0.0, second(i) / positions.rows());
    }
    scales = scales.array().sqrt();
    return scales.allFinite() && (scales.array() > 0.0).all();
}

int InverseDistanceDescriptor::featureDimension(
    const AtomsConfiguration& conf_info)
{
    return static_cast<int>(featurePairtypes(conf_info).size());
}

std::vector<int> InverseDistanceDescriptor::featurePairtypes(
    const AtomsConfiguration& conf_info)
{
    const Eigen::Index N_mov = conf_info.atoms_mov.type.size();
    const Eigen::Index N_fro = conf_info.atoms_froz_active.type.size();

    std::vector<int> pt;
    pt.reserve(
        static_cast<std::size_t>(N_mov * (N_mov - 1) / 2 + N_mov * N_fro));

    // Moving-moving pairs: j=0..N_mov-2, i=j+1..N_mov-1
    for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
        for (Eigen::Index i = j + 1; i < N_mov; ++i) {
            const Index_t pair = moving_pairtype(conf_info, i, j);
            if (!is_active_pairtype(conf_info, pair)) continue;
            pt.push_back(static_cast<int>(pair));
        }
    }

    // Moving-frozen pairs: j=0..N_mov-1, i=0..N_fro-1
    for (Eigen::Index j = 0; j < N_mov; ++j) {
        for (Eigen::Index i = 0; i < N_fro; ++i) {
            const Index_t pair = frozen_pairtype(conf_info, i, j);
            if (!is_active_pairtype(conf_info, pair)) continue;
            pt.push_back(static_cast<int>(pair));
        }
    }

    return pt;
}

void InverseDistanceDescriptor::compute(const Coord& x,
                                        const AtomsConfiguration& conf_info,
                                        Eigen::VectorXd& phi)
{
    if (conf_info.pair_cutoff > 0.0) {
        fillDenseCutoffDescriptor(x, conf_info, &phi, nullptr, nullptr,
                                  nullptr);
        return;
    }

    const Eigen::Index N_mov = conf_info.atoms_mov.type.size();
    const Eigen::Index N_fro = conf_info.atoms_froz_active.type.size();
    int d_feat = featureDimension(conf_info);
    phi.resize(d_feat);
    const geometry::PairBox box(conf_info.cell);

    int f = 0;

    // Moving-moving pairs
    for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        for (Eigen::Index i = j + 1; i < N_mov; ++i) {
            if (!is_active_pairtype(conf_info,
                                    moving_pairtype(conf_info, i, j)))
                continue;
            Eigen::Vector3d xi = coord::at(x, 0, static_cast<Index_t>(i));
            double r = box.displacement(xi, xj).norm();
            phi(f++) = 1.0 / r;
        }
    }

    // Moving-frozen pairs
    for (Eigen::Index j = 0; j < N_mov; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        for (Eigen::Index i = 0; i < N_fro; ++i) {
            if (!is_active_pairtype(conf_info,
                                    frozen_pairtype(conf_info, i, j)))
                continue;
            Eigen::Vector3d fi =
                coord::at(conf_info.atoms_froz_active.positions, 0,
                          static_cast<Index_t>(i));
            double r = box.displacement(fi, xj).norm();
            phi(f++) = 1.0 / r;
        }
    }
}

void InverseDistanceDescriptor::computeWithJacobian(
    const Coord& x, const AtomsConfiguration& conf_info, Eigen::VectorXd& phi,
    EigenMatrix& J_phi)
{
    if (conf_info.pair_cutoff > 0.0) {
        fillDenseCutoffDescriptor(x, conf_info, &phi, &J_phi, nullptr, nullptr);
        return;
    }

    const Eigen::Index N_mov = conf_info.atoms_mov.type.size();
    const Eigen::Index N_fro = conf_info.atoms_froz_active.type.size();
    Eigen::Index D = 3 * N_mov;
    int d_feat = featureDimension(conf_info);

    phi.resize(d_feat);
    J_phi.resize(d_feat, D);
    J_phi.setZero();
    const geometry::PairBox box(conf_info.cell);

    int f = 0;

    // Moving-moving pairs: d(1/r)/d(x_j) = -(x_j - x_i) / r^3
    //                       d(1/r)/d(x_i) = +(x_j - x_i) / r^3
    // Pair convention: (j, i) with j < i, matching dist_at.
    for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        for (Eigen::Index i = j + 1; i < N_mov; ++i) {
            if (!is_active_pairtype(conf_info,
                                    moving_pairtype(conf_info, i, j)))
                continue;
            Eigen::Vector3d xi = coord::at(x, 0, static_cast<Index_t>(i));
            Eigen::Vector3d delta = box.displacement(xi, xj);
            double r = delta.norm();
            double inv_r = 1.0 / r;
            double inv_r3 = inv_r * inv_r * inv_r;
            phi(f) = inv_r;

            // grad = -delta / r^3 = d(1/r)/d(x_j)
            Eigen::Vector3d neg_grad = delta * inv_r3;
            for (int d = 0; d < 3; ++d) {
                J_phi(f, 3 * j + d) = -neg_grad(d);  // d(1/r)/d(x_j)
                J_phi(f, 3 * i + d) = neg_grad(d);   // d(1/r)/d(x_i)
            }
            ++f;
        }
    }

    // Moving-frozen pairs: only the moving atom (j) has a gradient
    //   d(1/r)/d(x_j) = -(x_j - x_fro) / r^3
    for (Eigen::Index j = 0; j < N_mov; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        for (Eigen::Index i = 0; i < N_fro; ++i) {
            if (!is_active_pairtype(conf_info,
                                    frozen_pairtype(conf_info, i, j)))
                continue;
            Eigen::Vector3d fi =
                coord::at(conf_info.atoms_froz_active.positions, 0,
                          static_cast<Index_t>(i));
            Eigen::Vector3d delta = box.displacement(fi, xj);
            double r = delta.norm();
            double inv_r = 1.0 / r;
            double inv_r3 = inv_r * inv_r * inv_r;
            phi(f) = inv_r;

            for (int d = 0; d < 3; ++d) {
                J_phi(f, 3 * j + d) = -delta(d) * inv_r3;
            }
            ++f;
        }
    }
}

void InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
    const Coord& x, const AtomsConfiguration& conf_info,
    const Eigen::VectorXd& direction, Eigen::VectorXd& phi, EigenMatrix& J_phi,
    EigenMatrix& H_phi_direction)
{
    if (conf_info.pair_cutoff > 0.0) {
        fillDenseCutoffDescriptor(x, conf_info, &phi, &J_phi, &H_phi_direction,
                                  &direction);
        return;
    }

    const Eigen::Index N_mov = conf_info.atoms_mov.type.size();
    const Eigen::Index N_fro = conf_info.atoms_froz_active.type.size();
    Eigen::Index D = 3 * N_mov;
    int d_feat = featureDimension(conf_info);

    phi.resize(d_feat);
    J_phi.resize(d_feat, D);
    J_phi.setZero();
    H_phi_direction.resize(d_feat, D);
    H_phi_direction.setZero();
    const geometry::PairBox box(conf_info.cell);

    auto direction_at = [&](Eigen::Index atom) {
        return Eigen::Vector3d(direction(3 * atom + 0), direction(3 * atom + 1),
                               direction(3 * atom + 2));
    };

    int f = 0;

    for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        Eigen::Vector3d vj = direction_at(j);
        for (Eigen::Index i = j + 1; i < N_mov; ++i) {
            if (!is_active_pairtype(conf_info,
                                    moving_pairtype(conf_info, i, j)))
                continue;
            Eigen::Vector3d xi = coord::at(x, 0, static_cast<Index_t>(i));
            Eigen::Vector3d vi = direction_at(i);
            Eigen::Vector3d delta = box.displacement(xi, xj);
            Eigen::Vector3d delta_v = vj - vi;
            double r = delta.norm();
            double inv_r = 1.0 / r;
            double inv_r3 = inv_r * inv_r * inv_r;
            double inv_r5 = inv_r3 * inv_r * inv_r;
            phi(f) = inv_r;

            const Eigen::Vector3d grad = delta * inv_r3;
            const Eigen::Vector3d dgrad =
                delta_v * inv_r3 - 3.0 * delta * delta.dot(delta_v) * inv_r5;
            for (int d = 0; d < 3; ++d) {
                J_phi(f, 3 * j + d) = -grad(d);
                J_phi(f, 3 * i + d) = grad(d);
                H_phi_direction(f, 3 * j + d) = -dgrad(d);
                H_phi_direction(f, 3 * i + d) = dgrad(d);
            }
            ++f;
        }
    }

    for (Eigen::Index j = 0; j < N_mov; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        Eigen::Vector3d vj = direction_at(j);
        for (Eigen::Index i = 0; i < N_fro; ++i) {
            if (!is_active_pairtype(conf_info,
                                    frozen_pairtype(conf_info, i, j)))
                continue;
            Eigen::Vector3d fi =
                coord::at(conf_info.atoms_froz_active.positions, 0,
                          static_cast<Index_t>(i));
            Eigen::Vector3d delta = box.displacement(fi, xj);
            double r = delta.norm();
            double inv_r = 1.0 / r;
            double inv_r3 = inv_r * inv_r * inv_r;
            double inv_r5 = inv_r3 * inv_r * inv_r;
            phi(f) = inv_r;

            const Eigen::Vector3d grad = delta * inv_r3;
            const Eigen::Vector3d dgrad =
                vj * inv_r3 - 3.0 * delta * delta.dot(vj) * inv_r5;
            for (int d = 0; d < 3; ++d) {
                J_phi(f, 3 * j + d) = -grad(d);
                H_phi_direction(f, 3 * j + d) = -dgrad(d);
            }
            ++f;
        }
    }
}

void InverseDistanceDescriptor::computeDirectionalHessian(
    const Coord& x, const AtomsConfiguration& conf_info,
    const Eigen::VectorXd& direction, EigenMatrix& H_phi_direction)
{
    if (conf_info.pair_cutoff > 0.0) {
        fillDenseCutoffDescriptor(x, conf_info, nullptr, nullptr,
                                  &H_phi_direction, &direction);
        return;
    }

    const Eigen::Index N_mov = conf_info.atoms_mov.type.size();
    const Eigen::Index N_fro = conf_info.atoms_froz_active.type.size();
    Eigen::Index D = 3 * N_mov;
    int d_feat = featureDimension(conf_info);

    H_phi_direction.resize(d_feat, D);
    H_phi_direction.setZero();
    const geometry::PairBox box(conf_info.cell);

    auto direction_at = [&](Eigen::Index atom) {
        return Eigen::Vector3d(direction(3 * atom + 0), direction(3 * atom + 1),
                               direction(3 * atom + 2));
    };

    int f = 0;

    for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        Eigen::Vector3d vj = direction_at(j);
        for (Eigen::Index i = j + 1; i < N_mov; ++i) {
            if (!is_active_pairtype(conf_info,
                                    moving_pairtype(conf_info, i, j)))
                continue;
            Eigen::Vector3d xi = coord::at(x, 0, static_cast<Index_t>(i));
            Eigen::Vector3d vi = direction_at(i);
            Eigen::Vector3d delta = box.displacement(xi, xj);
            Eigen::Vector3d delta_v = vj - vi;
            double r = delta.norm();
            double inv_r = 1.0 / r;
            double inv_r3 = inv_r * inv_r * inv_r;
            double inv_r5 = inv_r3 * inv_r * inv_r;

            const Eigen::Vector3d dgrad =
                delta_v * inv_r3 - 3.0 * delta * delta.dot(delta_v) * inv_r5;
            for (int d = 0; d < 3; ++d) {
                H_phi_direction(f, 3 * j + d) = -dgrad(d);
                H_phi_direction(f, 3 * i + d) = dgrad(d);
            }
            ++f;
        }
    }

    for (Eigen::Index j = 0; j < N_mov; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        Eigen::Vector3d vj = direction_at(j);
        for (Eigen::Index i = 0; i < N_fro; ++i) {
            if (!is_active_pairtype(conf_info,
                                    frozen_pairtype(conf_info, i, j)))
                continue;
            Eigen::Vector3d fi =
                coord::at(conf_info.atoms_froz_active.positions, 0,
                          static_cast<Index_t>(i));
            Eigen::Vector3d delta = box.displacement(fi, xj);
            double r = delta.norm();
            double inv_r = 1.0 / r;
            double inv_r3 = inv_r * inv_r * inv_r;
            double inv_r5 = inv_r3 * inv_r * inv_r;

            const Eigen::Vector3d dgrad =
                vj * inv_r3 - 3.0 * delta * delta.dot(vj) * inv_r5;
            for (int d = 0; d < 3; ++d) {
                H_phi_direction(f, 3 * j + d) = -dgrad(d);
            }
            ++f;
        }
    }
}

std::vector<InverseDistanceDescriptor::WeightedPairCurvatureBlock>
InverseDistanceDescriptor::weightedPairCurvatureBlocks(
    const Coord& x, const AtomsConfiguration& conf_info,
    const Eigen::VectorXd& feature_weights, double far_radius)
{
    validateFarRadius(far_radius);
    if (x.rows() != 1)
        throw std::invalid_argument("a descriptor requires one geometry row");
    const Eigen::Index N_mov = conf_info.atoms_mov.type.size();
    const Eigen::Index N_fro = conf_info.atoms_froz_active.type.size();
    if (x.cols() != 3 * N_mov || !x.allFinite())
        throw std::invalid_argument(
            "descriptor coordinates have incompatible dimensions");

    std::vector<WeightedPairCurvatureBlock> blocks;
    if (far_radius > 0.0) {
        const auto rows = radialPairFeatures(x, conf_info, far_radius);
        const auto& features = rows.front();
        if (feature_weights.size() !=
            static_cast<Eigen::Index>(features.size()))
            throw std::invalid_argument(
                "descriptor curvature weights have incompatible size");
        blocks.reserve(features.size());
        for (std::size_t index = 0; index < features.size(); ++index) {
            const auto& feature = features[index];
            const double w = feature_weights(static_cast<Eigen::Index>(index));
            if (w == 0.0 || feature.hessian.isZero(0.0)) continue;
            blocks.push_back({feature.first, feature.second,
                              feature.second < N_mov, w * feature.hessian});
        }
        return blocks;
    }

    if (conf_info.pair_cutoff > 0.0) {
        const Eigen::Index size = featureDimension(conf_info);
        if (feature_weights.size() != size)
            throw std::invalid_argument(
                "descriptor curvature weights have incompatible size");
        const auto rows = cutoffPairFeatures(x, conf_info);
        std::map<std::pair<Eigen::Index, Eigen::Index>,
                 const CutoffPairFeature*>
            pairs;
        for (const auto& pair: rows.front())
            pairs[{pair.first, pair.second}] = &pair;
        blocks.reserve(rows.front().size());
        Eigen::Index index = 0;
        const auto append = [&](Eigen::Index first, Eigen::Index second) {
            const auto found = pairs.find({first, second});
            const double w = feature_weights(index++);
            if (found != pairs.end() && w != 0.0) {
                const auto& pair = *found->second;
                if (!pair.hessian.isZero(0.0)) {
                    blocks.push_back({pair.first, pair.second,
                                      pair.second < N_mov, w * pair.hessian});
                }
            }
        };
        for (Eigen::Index j = 0; j < N_mov; ++j)
            for (Eigen::Index i = j + 1; i < N_mov; ++i)
                if (is_active_pairtype(conf_info,
                                       moving_pairtype(conf_info, i, j)))
                    append(j, i);
        for (Eigen::Index j = 0; j < N_mov; ++j)
            for (Eigen::Index i = 0; i < N_fro; ++i)
                if (is_active_pairtype(conf_info,
                                       frozen_pairtype(conf_info, i, j)))
                    append(j, N_mov + i);
        return blocks;
    }

    const Eigen::Index d_feat = featureDimension(conf_info);
    if (feature_weights.size() != d_feat)
        throw std::invalid_argument(
            "descriptor curvature weights have incompatible size");
    blocks.reserve(static_cast<std::size_t>(d_feat));
    const geometry::PairBox box(conf_info.cell);
    Eigen::Index f = 0;

    for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
        const Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        for (Eigen::Index i = j + 1; i < N_mov; ++i) {
            if (!is_active_pairtype(conf_info,
                                    moving_pairtype(conf_info, i, j)))
                continue;
            const double w = feature_weights(f++);
            if (w == 0.0) continue;
            const Eigen::Vector3d xi = coord::at(x, 0, static_cast<Index_t>(i));
            const Eigen::Vector3d delta = box.displacement(xi, xj);
            const double r = delta.norm();
            const double inv_r = 1.0 / r;
            const double inv_r3 = inv_r * inv_r * inv_r;
            const double inv_r5 = inv_r3 * inv_r * inv_r;
            const Eigen::Matrix3d h_pair =
                (-inv_r3 * Eigen::Matrix3d::Identity() +
                 (3.0 * inv_r5) * (delta * delta.transpose()));
            blocks.push_back({j, i, true, w * h_pair});
        }
    }

    for (Eigen::Index j = 0; j < N_mov; ++j) {
        const Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        for (Eigen::Index i = 0; i < N_fro; ++i) {
            if (!is_active_pairtype(conf_info,
                                    frozen_pairtype(conf_info, i, j)))
                continue;
            const double w = feature_weights(f++);
            if (w == 0.0) continue;
            const Eigen::Vector3d fi =
                coord::at(conf_info.atoms_froz_active.positions, 0,
                          static_cast<Index_t>(i));
            const Eigen::Vector3d delta = box.displacement(fi, xj);
            const double r = delta.norm();
            const double inv_r = 1.0 / r;
            const double inv_r3 = inv_r * inv_r * inv_r;
            const double inv_r5 = inv_r3 * inv_r * inv_r;
            const Eigen::Matrix3d h_pair =
                (-inv_r3 * Eigen::Matrix3d::Identity() +
                 (3.0 * inv_r5) * (delta * delta.transpose()));
            blocks.push_back({j, N_mov + i, false, w * h_pair});
        }
    }

    return blocks;
}

void InverseDistanceDescriptor::addWeightedPairCurvatureAction(
    const std::vector<WeightedPairCurvatureBlock>& blocks,
    const Eigen::MatrixXd& directions, Eigen::MatrixXd& out)
{
    const Eigen::Index cols = directions.cols();
    if (cols == 0 || blocks.empty()) return;
    Eigen::Matrix<double, 3, Eigen::Dynamic> relative(3, cols);
    Eigen::Matrix<double, 3, Eigen::Dynamic> contribution(3, cols);
    for (const auto& entry: blocks) {
        const Eigen::Index first_offset = 3 * entry.first;
        relative = directions.middleRows<3>(first_offset);
        if (entry.second_is_moving)
            relative -= directions.middleRows<3>(3 * entry.second);
        contribution.noalias() = entry.block * relative;
        out.middleRows<3>(first_offset) += contribution;
        if (entry.second_is_moving)
            out.middleRows<3>(3 * entry.second) -= contribution;
    }
}

void InverseDistanceDescriptor::addWeightedPairCurvatureMatrix(
    const std::vector<WeightedPairCurvatureBlock>& blocks,
    Eigen::MatrixXd& hessian)
{
    for (const auto& entry: blocks) {
        const Eigen::Index a = 3 * entry.first;
        hessian.block<3, 3>(a, a) += entry.block;
        if (entry.second_is_moving) {
            const Eigen::Index b = 3 * entry.second;
            hessian.block<3, 3>(a, b) -= entry.block;
            hessian.block<3, 3>(b, a) -= entry.block;
            hessian.block<3, 3>(b, b) += entry.block;
        }
    }
}

void InverseDistanceDescriptor::computeWeightedHessianPairs(
    const Coord& x, const AtomsConfiguration& conf_info,
    const Eigen::VectorXd& feature_weights,
    std::vector<priors::PriorHessianPair>& hessian_pairs, double far_radius)
{
    validateFarRadius(far_radius);
    if (x.rows() != 1)
        throw std::invalid_argument("a descriptor requires one geometry row");
    const Eigen::Index moving = conf_info.atoms_mov.type.size();
    const Eigen::Index frozen = conf_info.atoms_froz_active.type.size();
    if (x.cols() != 3 * moving || !x.allFinite() ||
        !feature_weights.allFinite())
        throw std::invalid_argument(
            "descriptor Hessian feature weights or coordinates are invalid");

    if (far_radius > 0.0) {
        const auto rows = radialPairFeatures(x, conf_info, far_radius);
        const auto& features = rows.front();
        if (feature_weights.size() !=
            static_cast<Eigen::Index>(features.size()))
            throw std::invalid_argument(
                "descriptor Hessian feature weights have incompatible "
                "dimensions");
        hessian_pairs.clear();
        hessian_pairs.reserve(features.size());
        for (Eigen::Index index = 0;
             index < static_cast<Eigen::Index>(features.size()); ++index) {
            const double weight = feature_weights(index);
            const auto& feature = features[static_cast<std::size_t>(index)];
            if (weight == 0.0 || feature.hessian.isZero(0.0)) continue;
            hessian_pairs.push_back(
                {3 * feature.first,
                 feature.second < moving ? 3 * feature.second : -1,
                 weight * feature.hessian});
        }
        return;
    }

    const Eigen::Index size = featureDimension(conf_info);
    if (feature_weights.size() != size)
        throw std::invalid_argument(
            "descriptor Hessian feature weights have incompatible dimensions");

    if (conf_info.pair_cutoff > 0.0) {
        const auto rows = cutoffPairFeatures(x, conf_info);
        std::map<std::pair<Eigen::Index, Eigen::Index>,
                 const CutoffPairFeature*>
            pairs;
        for (const auto& pair: rows.front())
            pairs[{pair.first, pair.second}] = &pair;
        hessian_pairs.clear();
        hessian_pairs.reserve(rows.front().size());
        Eigen::Index index = 0;
        const auto append = [&](Eigen::Index first, Eigen::Index second) {
            const auto found = pairs.find({first, second});
            if (found != pairs.end()) {
                const double weight = feature_weights(index);
                if (weight != 0.0) {
                    const auto& pair = *found->second;
                    hessian_pairs.push_back({3 * first,
                                             second < moving ? 3 * second : -1,
                                             weight * pair.hessian});
                }
            }
            ++index;
        };
        for (Eigen::Index j = 0; j < moving; ++j)
            for (Eigen::Index i = j + 1; i < moving; ++i)
                if (is_active_pairtype(conf_info,
                                       moving_pairtype(conf_info, i, j)))
                    append(j, i);
        for (Eigen::Index j = 0; j < moving; ++j)
            for (Eigen::Index i = 0; i < frozen; ++i)
                if (is_active_pairtype(conf_info,
                                       frozen_pairtype(conf_info, i, j)))
                    append(j, moving + i);
        return;
    }

    const geometry::PairBox box(conf_info.cell);
    hessian_pairs.clear();
    hessian_pairs.reserve(static_cast<std::size_t>(size));
    Eigen::Index f = 0;

    for (Eigen::Index j = 0; j < moving - 1; ++j) {
        const Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        for (Eigen::Index i = j + 1; i < moving; ++i) {
            if (!is_active_pairtype(conf_info,
                                    moving_pairtype(conf_info, i, j)))
                continue;
            const double weight = feature_weights(f++);
            if (weight == 0.0) continue;
            const Eigen::Vector3d xi = coord::at(x, 0, static_cast<Index_t>(i));
            const Eigen::Vector3d delta = box.displacement(xi, xj);
            const double r = delta.norm();
            const double inv_r = 1.0 / r;
            const double inv_r3 = inv_r * inv_r * inv_r;
            const double inv_r5 = inv_r3 * inv_r * inv_r;
            const Eigen::Matrix3d pair_hessian =
                3.0 * inv_r5 * (delta * delta.transpose()) -
                inv_r3 * Eigen::Matrix3d::Identity();
            hessian_pairs.push_back({3 * j, 3 * i, weight * pair_hessian});
        }
    }

    for (Eigen::Index j = 0; j < moving; ++j) {
        const Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        for (Eigen::Index i = 0; i < frozen; ++i) {
            if (!is_active_pairtype(conf_info,
                                    frozen_pairtype(conf_info, i, j)))
                continue;
            const double weight = feature_weights(f++);
            if (weight == 0.0) continue;
            const Eigen::Vector3d fi =
                coord::at(conf_info.atoms_froz_active.positions, 0,
                          static_cast<Index_t>(i));
            const Eigen::Vector3d delta = box.displacement(fi, xj);
            const double r = delta.norm();
            const double inv_r = 1.0 / r;
            const double inv_r3 = inv_r * inv_r * inv_r;
            const double inv_r5 = inv_r3 * inv_r * inv_r;
            const Eigen::Matrix3d pair_hessian =
                3.0 * inv_r5 * (delta * delta.transpose()) -
                inv_r3 * Eigen::Matrix3d::Identity();
            hessian_pairs.push_back({3 * j, -1, weight * pair_hessian});
        }
    }
}

}  // namespace gpr
