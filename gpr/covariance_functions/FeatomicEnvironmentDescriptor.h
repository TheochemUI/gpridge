// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_FEATOMICENVIRONMENTDESCRIPTOR_H_
#define GPR_FEATOMICENVIRONMENTDESCRIPTOR_H_

#include <Eigen/QR>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <featomic.hpp>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../structures/Structures.h"
#include "../auxiliary/CutoffNeighbors.h"
#include "../auxiliary/MinImage.h"
#include "SpeciesEnvironmentKernel.h"

namespace gpr {

/// Normalized, species-resolved SOAP and its Cartesian position derivatives.
/// The element vocabulary is fixed for the lifetime of the descriptor, so
/// crossing a neighbor cutoff cannot change the covariance feature layout.
class FeatomicEnvironmentDescriptor {
public:
    FeatomicEnvironmentDescriptor(
        std::vector<int> atomic_numbers, double cutoff = 4.0,
        const Eigen::Matrix3d& cell = Eigen::Matrix3d::Zero(),
        std::array<bool, 3> periodic = {false, false, false})
        : atomic_numbers_(std::move(atomic_numbers)),
          cell_(cell),
          periodic_(periodic),
          calculator_("soap_power_spectrum", parameters(cutoff)),
          keys_(makeKeys(atomic_numbers_))
    {
        if (!cell_.allFinite())
            throw std::invalid_argument("SOAP cell must be finite");
    }

    /// Keep frozen environments in the energy sum while differentiating only
    /// the moving Cartesian coordinates supplied by the GP. With gradients
    /// disabled, values and species retain their layout and jacobians is empty.
    static SpeciesEnvironmentKernel::Descriptor forConfiguration(
        const AtomsConfiguration& configuration, double cutoff = 4.0,
        bool gradients = true)
    {
        auto supported =
            forConfigurationSupported(configuration, cutoff, gradients);
        return [supported =
                    std::move(supported)](const Eigen::VectorXd& positions) {
            return denseEnvironments(supported(positions));
        };
    }

    /// Cartesian derivatives retain their original moving-coordinate indices
    /// without allocating absent rows for each atomic environment.
    static SpeciesEnvironmentKernel::SupportedDescriptor
    forConfigurationSupported(const AtomsConfiguration& configuration,
                              double cutoff = 4.0, bool gradients = true)
    {
        const Eigen::Index atoms = configuration.atomicNrs.size();
        const bool all_moving = configuration.atoms_mov.type.size() == atoms &&
                                configuration.is_frozen.size() == 0;
        if (atoms == 0 ||
            (!all_moving && (configuration.positions.size() != 3 * atoms ||
                             configuration.is_frozen.size() != atoms)))
            throw std::invalid_argument(
                "SOAP requires atomic numbers and frozen-atom flags");
        std::vector<int> numbers(atoms);
        std::vector<Eigen::Index> moving;
        for (Eigen::Index atom = 0; atom < atoms; ++atom) {
            numbers[atom] = configuration.atomicNrs.data()[atom];
            if (all_moving ||
                configuration.is_frozen.data()[atom] == MOVING_ATOM)
                moving.push_back(atom);
        }
        if (moving.empty() ||
            moving.size() != configuration.atoms_mov.type.size())
            throw std::invalid_argument(
                "SOAP moving-atom order does not match the GP");
        Eigen::Matrix3d cell = Eigen::Matrix3d::Zero();
        std::array<bool, 3> periodic{false, false, false};
        if (geometry::cellIsMicLattice(configuration.cell)) {
            for (int axis = 0; axis < 3; ++axis) {
                for (int other = 0; other < 3; ++other)
                    cell(axis, other) = configuration.cell[3 * axis + other];
                periodic[axis] = cell.row(axis).squaredNorm() > 0.0;
            }
        }
        auto descriptor = std::make_shared<FeatomicEnvironmentDescriptor>(
            std::move(numbers), cutoff, cell, periodic);
        Eigen::VectorXd fixed = Eigen::VectorXd::Zero(3 * atoms);
        if (configuration.positions.size() == 3 * atoms)
            fixed = Eigen::Map<const Eigen::VectorXd>(
                configuration.positions.data(), configuration.positions.size());
        return [descriptor, moving = std::move(moving), fixed,
                gradients](const Eigen::VectorXd& positions) {
            if (positions.size() !=
                3 * static_cast<Eigen::Index>(moving.size()))
                throw std::invalid_argument(
                    "SOAP query has incompatible Cartesian dimensions");
            Eigen::VectorXd all = fixed;
            for (std::size_t atom = 0; atom < moving.size(); ++atom)
                all.segment<3>(3 * moving[atom]) =
                    positions.segment<3>(3 * atom);
            return descriptor->evaluate(all, moving, gradients);
        };
    }

    /// Disabling gradients computes the same normalized features without
    /// requesting position derivatives or allocating Jacobian blocks.
    [[nodiscard]] AtomicEnvironments operator()(
        const Eigen::VectorXd& positions, bool gradients = true) const
    {
        return denseEnvironments(supported(positions, gradients));
    }

    [[nodiscard]] SupportedAtomicEnvironments supported(
        const Eigen::VectorXd& positions, bool gradients = true) const
    {
        std::vector<Eigen::Index> atoms;
        if (gradients) {
            atoms.resize(atomic_numbers_.size());
            std::iota(atoms.begin(), atoms.end(), Eigen::Index{0});
        }
        return evaluate(positions, atoms, gradients);
    }

private:
    [[nodiscard]] SupportedAtomicEnvironments evaluate(
        const Eigen::VectorXd& positions,
        const std::vector<Eigen::Index>& derivative_atoms, bool gradients) const
    {
        if (positions.size() !=
                3 * static_cast<Eigen::Index>(atomic_numbers_.size()) ||
            !positions.allFinite())
            throw std::invalid_argument(
                "SOAP positions must match the element list");
        CartesianSystem system(atomic_numbers_, positions, cell_, periodic_);
        featomic::CalculationOptions options;
        if (gradients) options.gradients = {"positions"};
        options.selected_keys = keys_;
        auto tensor = calculator_.compute(system, options);
        tensor = tensor.keys_to_samples(std::string("center_type"));
        tensor = tensor.keys_to_properties(
            std::vector<std::string>{"neighbor_1_type", "neighbor_2_type"});
        auto block = tensor.block_by_id(0);
        const auto values = block.values();
        const auto samples = block.samples();
        const auto atom_column = column(samples, "atom");
        const auto n_features = static_cast<Eigen::Index>(values.shape()[1]);
        const auto n_atoms = static_cast<Eigen::Index>(atomic_numbers_.size());
        SupportedAtomicEnvironments result;
        result.atomic_numbers = atomic_numbers_;
        result.values = Eigen::MatrixXd::Zero(n_atoms, n_features);
        // Keep a borrowed label view alive for indexing without copying
        // metatensor's noncopyable array wrapper.
        const auto& sample_labels = samples.values();
        for (std::size_t row = 0; row < samples.count(); ++row) {
            const Eigen::Index atom = sample_labels(row, atom_column);
            if (atom < 0 || atom >= n_atoms)
                throw std::runtime_error("SOAP sample atom is out of range");
            for (Eigen::Index feature = 0; feature < n_features; ++feature)
                result.values(atom, feature) = values(row, feature);
        }
        if (gradients) {
            result.dimensions = 3 * derivative_atoms.size();
            result.support.resize(n_atoms);
            std::vector<Eigen::Index> derivative_index(n_atoms, -1);
            for (std::size_t index = 0; index < derivative_atoms.size();
                 ++index)
                derivative_index[derivative_atoms[index]] =
                    static_cast<Eigen::Index>(index);
            auto gradient = block.gradient("positions");
            const auto gradient_values = gradient.values();
            const auto gradient_samples = gradient.samples();
            const auto gradient_atom = column(gradient_samples, "atom");
            const auto gradient_sample = column(gradient_samples, "sample");
            const auto& gradient_labels = gradient_samples.values();
            for (std::size_t row = 0; row < gradient_samples.count(); ++row) {
                const Eigen::Index sample =
                    gradient_labels(row, gradient_sample);
                const Eigen::Index moved = gradient_labels(row, gradient_atom);
                if (sample < 0 ||
                    static_cast<std::size_t>(sample) >= samples.count() ||
                    moved < 0 || moved >= n_atoms)
                    throw std::runtime_error(
                        "SOAP gradient sample is out of range");
                const Eigen::Index center = sample_labels(
                    static_cast<std::size_t>(sample), atom_column);
                if (center < 0 || center >= n_atoms)
                    throw std::runtime_error(
                        "SOAP gradient atom is out of range");
                const auto atom =
                    derivative_index[static_cast<std::size_t>(moved)];
                if (atom < 0) continue;
                for (Eigen::Index xyz = 0; xyz < 3; ++xyz)
                    result.support[center].push_back(3 * atom + xyz);
            }
            result.jacobians.reserve(n_atoms);
            for (auto& support: result.support) {
                std::sort(support.begin(), support.end());
                support.erase(std::unique(support.begin(), support.end()),
                              support.end());
                result.jacobians.push_back(
                    Eigen::MatrixXd::Zero(support.size(), n_features));
            }
            // Repeated labels accumulate in tensor order, including periodic
            // images of the same physical atom.
            for (std::size_t row = 0; row < gradient_samples.count(); ++row) {
                const Eigen::Index sample =
                    gradient_labels(row, gradient_sample);
                const Eigen::Index moved = gradient_labels(row, gradient_atom);
                if (sample < 0 ||
                    static_cast<std::size_t>(sample) >= samples.count() ||
                    moved < 0 || moved >= n_atoms)
                    throw std::runtime_error(
                        "SOAP gradient sample is out of range");
                const Eigen::Index center = sample_labels(
                    static_cast<std::size_t>(sample), atom_column);
                if (center < 0 || center >= n_atoms)
                    throw std::runtime_error(
                        "SOAP gradient atom is out of range");
                const auto atom =
                    derivative_index[static_cast<std::size_t>(moved)];
                if (atom < 0) continue;
                const auto& support = result.support[center];
                const auto first =
                    std::lower_bound(support.begin(), support.end(), 3 * atom);
                const Eigen::Index offset = first - support.begin();
                for (Eigen::Index xyz = 0; xyz < 3; ++xyz)
                    for (Eigen::Index feature = 0; feature < n_features;
                         ++feature)
                        result.jacobians[center](offset + xyz, feature) +=
                            gradient_values(row, xyz, feature);
            }
        }
        for (Eigen::Index atom = 0; atom < n_atoms; ++atom) {
            const double norm = result.values.row(atom).norm();
            if (!(norm > 0.0) || !std::isfinite(norm))
                throw std::runtime_error(
                    "SOAP environment must have finite nonzero norm");
            result.values.row(atom) /= norm;
            if (gradients) {
                auto& jacobian = result.jacobians[atom];
                const Eigen::VectorXd projection =
                    jacobian * result.values.row(atom).transpose();
                jacobian.noalias() -= projection * result.values.row(atom);
                jacobian /= norm;
                if (!jacobian.allFinite())
                    throw std::runtime_error(
                        "SOAP environment derivative must be finite");
            }
        }
        return result;
    }

private:
    static AtomicEnvironments denseEnvironments(
        SupportedAtomicEnvironments rows)
    {
        AtomicEnvironments result;
        result.atomic_numbers = std::move(rows.atomic_numbers);
        result.values = std::move(rows.values);
        result.jacobians.reserve(rows.jacobians.size());
        for (std::size_t atom = 0; atom < rows.jacobians.size(); ++atom) {
            Eigen::MatrixXd dense =
                Eigen::MatrixXd::Zero(rows.dimensions, result.values.cols());
            for (std::size_t row = 0; row < rows.support[atom].size(); ++row)
                dense.row(rows.support[atom][row]) =
                    rows.jacobians[atom].row(row);
            result.jacobians.push_back(std::move(dense));
        }
        return result;
    }

    /// Supplied neighbor lists retain independent periodicity for each cell
    /// vector, including rank-two surface cells and isolated molecules.
    class CartesianSystem final : public featomic::System {
    public:
        CartesianSystem(const std::vector<int>& numbers,
                        const Eigen::VectorXd& positions,
                        const Eigen::Matrix3d& cell,
                        std::array<bool, 3> periodic)
            : numbers_(numbers.begin(), numbers.end()),
              positions_(positions),
              cell_(cell),
              cell_metadata_(cell),
              periodic_(periodic),
              containing_(numbers.size())
        {
            for (int axis = 0; axis < 3; ++axis)
                if (periodic_[axis]) periodic_axes_.push_back(axis);
            if (periodic_axes_.empty()) {
                cell_metadata_.setZero();
                return;
            }
            Eigen::MatrixXd basis(3, periodic_axes_.size());
            for (std::size_t index = 0; index < periodic_axes_.size(); ++index)
                basis.col(index) = cell_.row(periodic_axes_[index]).transpose();
            const Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd>
                decomposition(basis);
            if (decomposition.rank() != basis.cols())
                throw std::invalid_argument(
                    "periodic SOAP cell vectors must be independent");
            // featomic's cell metadata requires a full-rank periodic cell.
            // Nonperiodic vectors complete its basis; every neighbor shift
            // along those vectors remains zero.
            Eigen::MatrixXd orthogonal = Eigen::MatrixXd::Zero(3, 3);
            int rank = 0;
            for (const int axis: periodic_axes_) {
                Eigen::Vector3d v = cell_.row(axis).transpose();
                for (int j = 0; j < rank; ++j)
                    v -= orthogonal.col(j).dot(v) * orthogonal.col(j);
                if (!(v.squaredNorm() > 0.0) || !v.allFinite())
                    throw std::invalid_argument(
                        "periodic SOAP cell vectors must be independent");
                orthogonal.col(rank++) = v.normalized();
            }
            for (int axis = 0; axis < 3; ++axis) {
                if (periodic_[axis]) continue;
                Eigen::Vector3d best = Eigen::Vector3d::Zero();
                for (int candidate = 0; candidate < 3; ++candidate) {
                    Eigen::Vector3d v = Eigen::Vector3d::Unit(candidate);
                    for (int j = 0; j < rank; ++j)
                        v -= orthogonal.col(j).dot(v) * orthogonal.col(j);
                    if (v.squaredNorm() > best.squaredNorm()) best = v;
                }
                if (!(best.squaredNorm() > 0.0) || !best.allFinite())
                    throw std::invalid_argument(
                        "periodic SOAP cell vectors must be independent");
                const Eigen::Vector3d direction = best.normalized();
                orthogonal.col(rank++) = direction;
                cell_metadata_.row(axis) = direction.transpose();
            }
        }

        uintptr_t size() const override
        {
            return numbers_.size();
        }
        const int32_t* types() const override
        {
            return numbers_.data();
        }
        const double* positions() const override
        {
            return positions_.data();
        }
        CellMatrix cell() const override
        {
            CellMatrix result{};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    result[i][j] = cell_metadata_(i, j);
            return result;
        }

        void compute_neighbors(double cutoff) override
        {
            // featomic asks again for every key and gradient pass. Positions
            // and cell are fixed for the system's lifetime, so one cutoff
            // has one list.
            if (neighbors_cutoff_ == cutoff) return;
            pairs_.clear();
            for (auto& list: containing_)
                list.clear();
            std::array<double, 9> cell{};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    cell[3 * i + j] = cell_metadata_(i, j);
            for (const auto& neighbor: geometry::cutoffNeighbors(
                     positions_.data(), size(), cell, periodic_, cutoff)) {
                const auto first = neighbor.first;
                const auto second = neighbor.second;
                const auto& shift = neighbor.shift;
                const Eigen::Vector3d vector =
                    positions_.segment<3>(3 * second) -
                    positions_.segment<3>(3 * first) +
                    cell_.transpose() *
                        Eigen::Vector3d(shift[0], shift[1], shift[2]);
                const double distance = vector.norm();
                if (!(distance > 0.0) || !std::isfinite(distance)) {
                    if (first != second || !std::isfinite(distance))
                        throw std::invalid_argument(
                            "SOAP neighbor atoms overlap");
                    continue;
                }
                featomic_pair_t pair{};
                pair.first = first;
                pair.second = second;
                pair.distance = distance;
                for (int axis = 0; axis < 3; ++axis) {
                    pair.vector[axis] = vector(axis);
                    pair.cell_shift_indices[axis] = shift[axis];
                }
                pairs_.push_back(pair);
                containing_[first].push_back(pair);
                containing_[second].push_back(pair);
            }
            neighbors_cutoff_ = cutoff;
        }

        const std::vector<featomic_pair_t>& pairs() const override
        {
            return pairs_;
        }
        const std::vector<featomic_pair_t>& pairs_containing(
            uintptr_t atom) const override
        {
            return containing_.at(atom);
        }

    private:
        std::vector<int32_t> numbers_;
        Eigen::VectorXd positions_;
        Eigen::Matrix3d cell_, cell_metadata_;
        std::array<bool, 3> periodic_;
        std::vector<int> periodic_axes_;
        std::vector<featomic_pair_t> pairs_;
        std::vector<std::vector<featomic_pair_t>> containing_;
        double neighbors_cutoff_ = std::numeric_limits<double>::quiet_NaN();
    };

    static std::size_t column(const metatensor::Labels& labels,
                              const std::string& name)
    {
        const auto names = labels.names();
        for (std::size_t i = 0; i < names.size(); ++i)
            if (name == names[i]) return i;
        throw std::runtime_error("SOAP labels lack " + name);
    }

    static metatensor::Labels makeKeys(const std::vector<int>& numbers)
    {
        const std::set<int> species(numbers.begin(), numbers.end());
        if (species.empty() || *species.begin() <= 0 || *species.rbegin() > 118)
            throw std::invalid_argument(
                "SOAP requires valid element identities");
        std::vector<int32_t> values;
        for (const int center: species)
            for (const int first: species)
                for (const int second: species)
                    if (first <= second)
                        values.insert(values.end(), {center, first, second});
        return metatensor::Labels(
            {"center_type", "neighbor_1_type", "neighbor_2_type"},
            values.data(), values.size() / 3);
    }

    static std::string parameters(double cutoff)
    {
        if (!(cutoff > 0.0) || !std::isfinite(cutoff))
            throw std::invalid_argument(
                "SOAP cutoff must be finite and positive");
        std::ostringstream stream;
        stream.precision(17);
        stream
            << R"({"cutoff":{"radius":)" << cutoff
            << R"(,"smoothing":{"type":"ShiftedCosine","width":)"
            << std::min(0.5, cutoff)
            << R"(}},"density":{"type":"Gaussian","width":0.3},"basis":{"type":"TensorProduct","max_angular":4,"radial":{"type":"Gto","max_radial":5}}})";
        return stream.str();
    }

    std::vector<int> atomic_numbers_;
    Eigen::Matrix3d cell_;
    std::array<bool, 3> periodic_;
    featomic::Calculator calculator_;
    metatensor::Labels keys_;
};

}  // namespace gpr

#endif  // GPR_FEATOMICENVIRONMENTDESCRIPTOR_H_
