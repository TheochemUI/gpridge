// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "EnvironmentAtomTypes.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <numbers>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "CutoffNeighbors.h"
#include "MinImage.h"
#include "ReactiveAtomTypes.h"
#ifdef GPR_HAS_RGDESC
#include "../covariance_functions/RgdescEnvironmentDescriptor.h"
#endif

namespace gpr::geometry {

namespace {

constexpr double kDistanceNoise = 1e-9;

struct NormalizedCell {
    std::array<double, 9> cell{};
    std::array<double, 9> linkcell_box{};
    Eigen::Matrix3d matrix = Eigen::Matrix3d::Zero();
    std::array<bool, 3> periodic{false, false, false};
    bool any_periodic = false;
};

NormalizedCell normalizeFrameCell(const EnvironmentFrame& frame)
{
    NormalizedCell out;
    for (double value: frame.cell) {
        if (!std::isfinite(value))
            throw std::invalid_argument("environment frame cell must be finite");
    }
    if (!cellIsMicLattice(frame.cell)) return out;

    for (int axis = 0; axis < 3; ++axis) {
        const Eigen::Vector3d row(frame.cell[3 * axis],
                                  frame.cell[3 * axis + 1],
                                  frame.cell[3 * axis + 2]);
        const bool axis_active =
            frame.periodic[static_cast<std::size_t>(axis)] &&
            row.squaredNorm() > 0.0;
        out.periodic[static_cast<std::size_t>(axis)] = axis_active;
        if (axis_active) {
            out.any_periodic = true;
            out.matrix.row(axis) = row.transpose();
            out.cell[3 * axis] = row(0);
            out.cell[3 * axis + 1] = row(1);
            out.cell[3 * axis + 2] = row(2);
        }
    }
    out.linkcell_box = out.cell;
    if (!out.any_periodic) return out;

    // Complete any open (non-periodic) zero-length axis with an orthogonal
    // unit basis vector so linkcell receives a full-rank cell while keeping
    // periodic[axis] == false (zero shift along open axes).
    Eigen::Matrix3d basis = Eigen::Matrix3d::Zero();
    int rank = 0;
    for (int axis = 0; axis < 3; ++axis) {
        if (!out.periodic[static_cast<std::size_t>(axis)]) continue;
        Eigen::Vector3d v = out.matrix.row(axis).transpose();
        for (int j = 0; j < rank; ++j)
            v -= basis.col(j).dot(v) * basis.col(j);
        if (!(v.squaredNorm() > 0.0) || !v.allFinite())
            throw std::invalid_argument(
                "periodic environment cell vectors must be independent");
        basis.col(rank++) = v.normalized();
    }
    for (int axis = 0; axis < 3; ++axis) {
        if (out.periodic[static_cast<std::size_t>(axis)]) continue;
        Eigen::Vector3d best = Eigen::Vector3d::Zero();
        for (int candidate = 0; candidate < 3; ++candidate) {
            Eigen::Vector3d v = Eigen::Vector3d::Unit(candidate);
            for (int j = 0; j < rank; ++j)
                v -= basis.col(j).dot(v) * basis.col(j);
            if (v.squaredNorm() > best.squaredNorm()) best = v;
        }
        if (!(best.squaredNorm() > 0.0) || !best.allFinite())
            throw std::invalid_argument(
                "periodic environment cell vectors must be independent");
        const Eigen::Vector3d dir = best.normalized();
        basis.col(rank++) = dir;
        out.linkcell_box[3 * axis] = dir(0);
        out.linkcell_box[3 * axis + 1] = dir(1);
        out.linkcell_box[3 * axis + 2] = dir(2);
    }
    return out;
}

void validateFrames(const std::vector<EnvironmentFrame>& frames)
{
    if (frames.empty() || frames.front().atomic_numbers.empty())
        throw std::invalid_argument(
            "at least one nonempty structure is required");
    const auto& numbers = frames.front().atomic_numbers;
    const auto n_atoms = static_cast<Eigen::Index>(numbers.size());
    for (const int z: numbers) {
        if (z <= 0 || z > 118)
            throw std::invalid_argument(
                "environment typing requires valid atomic numbers");
    }
    for (const auto& frame: frames) {
        if (frame.atomic_numbers != numbers)
            throw std::invalid_argument(
                "all structures must preserve element and atom order");
        if (frame.positions.size() != 3 * n_atoms ||
            !frame.positions.allFinite())
            throw std::invalid_argument(
                "positions must be finite and match atom count");
        for (double value: frame.cell) {
            if (!std::isfinite(value))
                throw std::invalid_argument("cell entries must be finite");
        }
    }
}

void normalizeRowsInPlace(Eigen::MatrixXd& values)
{
    for (Eigen::Index row = 0; row < values.rows(); ++row) {
        const double norm = values.row(row).norm();
        if (norm > 0.0 && std::isfinite(norm)) values.row(row) /= norm;
    }
}

std::vector<std::set<int>> bondedNeighbors(const EnvironmentFrame& frame,
                                           const NormalizedCell& cell)
{
    const std::size_t n_atoms = frame.atomic_numbers.size();
    std::vector<std::set<int>> graph(n_atoms);
    std::vector<double> radii(n_atoms, 0.0);
    double max_radius = 0.0;
    for (std::size_t i = 0; i < n_atoms; ++i) {
        radii[i] = covalentRadius(frame.atomic_numbers[i]);
        max_radius = std::max(max_radius, radii[i]);
    }
    const double max_cutoff = 1.25 * 2.0 * max_radius + 1e-9;
    const auto pairs = cutoffNeighbors(frame.positions.data(), n_atoms,
                                       cell.linkcell_box, cell.periodic,
                                       max_cutoff);
    for (const auto& pair: pairs) {
        const auto i = pair.first;
        const auto j = pair.second;
        const Eigen::Vector3d shift(static_cast<double>(pair.shift[0]),
                                    static_cast<double>(pair.shift[1]),
                                    static_cast<double>(pair.shift[2]));
        const Eigen::Vector3d vec =
            frame.positions.segment<3>(static_cast<Eigen::Index>(3 * j)) -
            frame.positions.segment<3>(static_cast<Eigen::Index>(3 * i)) +
            cell.matrix.transpose() * shift;
        const double dist = vec.norm();
        if (dist > 0.0 && dist < 1.25 * (radii[i] + radii[j])) {
            graph[i].insert(static_cast<int>(j));
            graph[j].insert(static_cast<int>(i));
        }
    }
    return graph;
}

std::vector<int> findReactiveAtoms(const std::vector<EnvironmentFrame>& frames,
                                   const std::vector<NormalizedCell>& cells)
{
    if (frames.size() <= 1) return {};
    const auto left = bondedNeighbors(frames.front(), cells.front());
    const auto right = bondedNeighbors(frames.back(), cells.back());
    std::vector<int> reactive;
    for (std::size_t i = 0; i < left.size(); ++i) {
        if (left[i] != right[i]) reactive.push_back(static_cast<int>(i));
    }
    return reactive;
}

Eigen::MatrixXd knnFeatureBlock(const EnvironmentFrame& frame,
                                const NormalizedCell& cell,
                                const std::map<int, std::size_t>& channels,
                                double cutoff, int neighbors)
{
    const std::size_t n_atoms = frame.atomic_numbers.size();
    const std::size_t n_species = channels.size();
    const auto width =
        static_cast<Eigen::Index>(n_species * static_cast<std::size_t>(neighbors) +
                                  1u);
    Eigen::MatrixXd block =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n_atoms), width);

    std::vector<double> radii(n_atoms, 0.0);
    for (std::size_t i = 0; i < n_atoms; ++i)
        radii[i] = covalentRadius(frame.atomic_numbers[i]);

    using Entry = std::pair<double, double>;
    std::vector<std::vector<Entry>> buckets(n_atoms * n_species);
    const auto pairs = cutoffNeighbors(frame.positions.data(), n_atoms,
                                       cell.linkcell_box, cell.periodic,
                                       cutoff);
    for (const auto& pair: pairs) {
        const auto i = pair.first;
        const auto j = pair.second;
        const bool zero_shift =
            pair.shift[0] == 0 && pair.shift[1] == 0 && pair.shift[2] == 0;
        if (i == j && zero_shift) continue;
        const Eigen::Vector3d shift(static_cast<double>(pair.shift[0]),
                                    static_cast<double>(pair.shift[1]),
                                    static_cast<double>(pair.shift[2]));
        const Eigen::Vector3d vec =
            frame.positions.segment<3>(static_cast<Eigen::Index>(3 * j)) -
            frame.positions.segment<3>(static_cast<Eigen::Index>(3 * i)) +
            cell.matrix.transpose() * shift;
        const double r = vec.norm();
        if (!(r > 0.0) || !std::isfinite(r))
            throw std::invalid_argument(
                "overlapping atoms have undefined radial environments");
        if (r >= cutoff) continue;
        const double weight =
            0.5 * (1.0 + std::cos(std::numbers::pi * r / cutoff));
        const double value = (radii[i] + radii[j]) * weight / r;
        const std::size_t ch_j = channels.at(frame.atomic_numbers[j]);
        const std::size_t ch_i = channels.at(frame.atomic_numbers[i]);
        buckets[i * n_species + ch_j].emplace_back(r, value);
        buckets[j * n_species + ch_i].emplace_back(r, value);
    }

    for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        for (std::size_t ch = 0; ch < n_species; ++ch) {
            auto& bucket = buckets[atom * n_species + ch];
            std::sort(bucket.begin(), bucket.end(),
                      [](const Entry& a, const Entry& b) {
                          return a.first < b.first ||
                                 (a.first == b.first && a.second < b.second);
                      });
            const std::size_t limit = std::min<std::size_t>(
                bucket.size(), static_cast<std::size_t>(neighbors));
            for (std::size_t rank = 0; rank < limit; ++rank) {
                block(static_cast<Eigen::Index>(atom),
                      static_cast<Eigen::Index>(
                          ch * static_cast<std::size_t>(neighbors) + rank)) =
                    bucket[rank].second;
            }
        }
        // A constant component preserves absolute radial magnitude under unit
        // normalization, including environments containing a single neighbor.
        block(static_cast<Eigen::Index>(atom), width - 1) = 1.0;
    }
    normalizeRowsInPlace(block);
    return block;
}

Eigen::MatrixXd rgdescFeatureBlock(const EnvironmentFrame& frame,
                                   const NormalizedCell& cell, double cutoff,
                                   bool use_ace)
{
#ifdef GPR_HAS_RGDESC
    const std::uint32_t max_radial = use_ace ? 4u : 5u;
    const std::uint32_t max_angular = 4u;
    const double gaussian_width = use_ace ? 0.35 : 0.3;
    const auto kind = use_ace ? RgdescEnvironmentDescriptor::Kind::Ace
                              : RgdescEnvironmentDescriptor::Kind::Soap;
    const Eigen::Matrix3d rgdesc_cell =
        cell.any_periodic
            ? Eigen::Matrix3d(
                  Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
                      cell.linkcell_box.data()))
            : Eigen::Matrix3d::Zero();
    RgdescEnvironmentDescriptor descriptor(frame.atomic_numbers, cutoff,
                                           rgdesc_cell, cell.periodic,
                                           max_radial, max_angular,
                                           gaussian_width, kind);
    AtomicEnvironments env = descriptor(frame.positions, /*gradients=*/false);
    normalizeRowsInPlace(env.values);
    return env.values;
#else
    (void)frame;
    (void)cell;
    (void)cutoff;
    (void)use_ace;
    throw std::invalid_argument(
        "in-process SOAP and ACE environment typing requires rgdesc support");
#endif
}

}  // namespace

bool hasExplicitRgdescDescriptorPrefix(std::string_view spec) noexcept
{
    return spec.starts_with("rgdesc:");
}

bool tryParseEnvironmentDescriptorSpec(
    std::string_view spec, EnvironmentDescriptorKind& kind) noexcept
{
    if (spec.starts_with("rgdesc:")) spec.remove_prefix(7);
    if (spec == "knn") {
        kind = EnvironmentDescriptorKind::Knn;
        return true;
    }
    if (spec == "soap") {
        kind = EnvironmentDescriptorKind::Soap;
        return true;
    }
    if (spec == "ace") {
        kind = EnvironmentDescriptorKind::Ace;
        return true;
    }
    if (spec == "knn+soap") {
        kind = EnvironmentDescriptorKind::KnnSoap;
        return true;
    }
    if (spec == "knn+ace") {
        kind = EnvironmentDescriptorKind::KnnAce;
        return true;
    }
    return false;
}

bool isInProcessEnvironmentTypesSpec(std::string_view path_or_spec)
{
    if (hasExplicitRgdescDescriptorPrefix(path_or_spec)) return true;
    EnvironmentDescriptorKind kind{};
    if (!tryParseEnvironmentDescriptorSpec(path_or_spec, kind)) return false;
    std::error_code ec;
    const bool exists = std::filesystem::is_regular_file(
        std::filesystem::path(path_or_spec), ec);
    return ec || !exists;
}

std::string_view environmentDescriptorName(
    EnvironmentDescriptorKind kind) noexcept
{
    switch (kind) {
        case EnvironmentDescriptorKind::Knn:
            return "knn";
        case EnvironmentDescriptorKind::Soap:
            return "soap";
        case EnvironmentDescriptorKind::Ace:
            return "ace";
        case EnvironmentDescriptorKind::KnnSoap:
            return "knn+soap";
        case EnvironmentDescriptorKind::KnnAce:
            return "knn+ace";
    }
    return "knn+soap";
}

double largestGapThreshold(const Eigen::MatrixXd& distances)
{
    if (distances.rows() != distances.cols() || !distances.allFinite())
        throw std::invalid_argument(
            "largestGapThreshold requires a finite square distance matrix");
    const Eigen::Index n = distances.rows();
    std::vector<double> values;
    values.reserve(static_cast<std::size_t>(n * (n - 1) / 2));
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = i + 1; j < n; ++j)
            values.push_back(distances(i, j));
    }
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    if (values.empty()) return 0.0;
    if (values.size() < 2) return values.back();

    double best_gap = -std::numeric_limits<double>::infinity();
    std::size_t best_cut = values.size() - 1;
    bool found = false;
    for (std::size_t k = 0; k + 1 < values.size(); ++k) {
        const double gap = values[k + 1] - values[k];
        const double lower_range = values[k] - values.front();
        if (gap > std::max(lower_range, kDistanceNoise)) {
            if (!found || gap > best_gap) {
                found = true;
                best_gap = gap;
                best_cut = k;
            }
        }
    }
    return found ? values[best_cut] : values.back();
}

std::vector<int> completeLinkageClasses(const Eigen::MatrixXd& distances,
                                        double threshold)
{
    const Eigen::Index n = distances.rows();
    if (distances.rows() != distances.cols() || !distances.allFinite() ||
        (distances.array() < 0.0).any() || !std::isfinite(threshold) ||
        threshold < 0.0) {
        throw std::invalid_argument(
            "a finite symmetric distance matrix and threshold are required");
    }
    if (n > 0) {
        const double scale =
            std::max(1.0, distances.cwiseAbs().maxCoeff());
        if ((distances - distances.transpose()).cwiseAbs().maxCoeff() >
            1e-8 * scale) {
            throw std::invalid_argument(
                "a finite symmetric distance matrix and threshold are "
                "required");
        }
    }
    std::vector<std::vector<int>> clusters;
    clusters.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < static_cast<int>(n); ++i)
        clusters.push_back({i});

    while (clusters.size() > 1) {
        double best_dist = std::numeric_limits<double>::infinity();
        std::size_t best_a = 0;
        std::size_t best_b = 1;
        for (std::size_t a = 0; a < clusters.size(); ++a) {
            for (std::size_t b = a + 1; b < clusters.size(); ++b) {
                double max_d = 0.0;
                for (const int i: clusters[a]) {
                    for (const int j: clusters[b])
                        max_d = std::max(max_d, distances(i, j));
                }
                if (max_d < best_dist) {
                    best_dist = max_d;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        if (best_dist > threshold) break;
        clusters[best_a].insert(clusters[best_a].end(),
                                clusters[best_b].begin(),
                                clusters[best_b].end());
        std::sort(clusters[best_a].begin(), clusters[best_a].end());
        clusters.erase(clusters.begin() +
                       static_cast<std::ptrdiff_t>(best_b));
    }

    std::vector<int> labels(static_cast<std::size_t>(n), 0);
    for (std::size_t label = 0; label < clusters.size(); ++label) {
        for (const int member: clusters[label])
            labels[static_cast<std::size_t>(member)] = static_cast<int>(label);
    }
    return labels;
}

EnvironmentAtomTypesResult assignEnvironmentAtomTypes(
    const std::vector<EnvironmentFrame>& frames,
    const EnvironmentAtomTypesOptions& options)
{
    validateFrames(frames);
    if (!(options.cutoff > 0.0) || !std::isfinite(options.cutoff) ||
        options.neighbors < 1) {
        throw std::invalid_argument(
            "cutoff and neighbor count must be finite and positive");
    }
    if (options.threshold.has_value() &&
        (!std::isfinite(*options.threshold) || *options.threshold < 0.0)) {
        throw std::invalid_argument(
            "environment clustering threshold must be finite and nonnegative");
    }

    std::vector<NormalizedCell> cells;
    cells.reserve(frames.size());
    for (const auto& frame: frames)
        cells.push_back(normalizeFrameCell(frame));

    const auto& numbers = frames.front().atomic_numbers;
    const std::size_t n_atoms = numbers.size();
    std::set<int> species_set(numbers.begin(), numbers.end());
    std::map<int, std::size_t> channels;
    for (const int z: species_set) {
        const std::size_t idx = channels.size();
        channels.emplace(z, idx);
    }

    const bool use_knn =
        options.descriptor == EnvironmentDescriptorKind::Knn ||
        options.descriptor == EnvironmentDescriptorKind::KnnSoap ||
        options.descriptor == EnvironmentDescriptorKind::KnnAce;
    const bool use_soap =
        options.descriptor == EnvironmentDescriptorKind::Soap ||
        options.descriptor == EnvironmentDescriptorKind::KnnSoap;
    const bool use_ace =
        options.descriptor == EnvironmentDescriptorKind::Ace ||
        options.descriptor == EnvironmentDescriptorKind::KnnAce;

    std::vector<Eigen::MatrixXd> frame_features;
    frame_features.reserve(frames.size());
    Eigen::Index total_cols = 0;
    for (std::size_t f = 0; f < frames.size(); ++f) {
        std::vector<Eigen::MatrixXd> blocks;
        if (use_knn)
            blocks.push_back(knnFeatureBlock(frames[f], cells[f], channels,
                                             options.cutoff,
                                             options.neighbors));
        if (use_soap)
            blocks.push_back(rgdescFeatureBlock(frames[f], cells[f],
                                                options.cutoff, false));
        if (use_ace)
            blocks.push_back(rgdescFeatureBlock(frames[f], cells[f],
                                                options.cutoff, true));
        Eigen::Index frame_cols = 0;
        for (const auto& blk: blocks)
            frame_cols += blk.cols();
        Eigen::MatrixXd combined(static_cast<Eigen::Index>(n_atoms),
                                 frame_cols);
        Eigen::Index col = 0;
        for (const auto& blk: blocks) {
            combined.middleCols(col, blk.cols()) = blk;
            col += blk.cols();
        }
        combined /= std::sqrt(static_cast<double>(blocks.size()));
        total_cols += frame_cols;
        frame_features.push_back(std::move(combined));
    }

    Eigen::MatrixXd features(static_cast<Eigen::Index>(n_atoms), total_cols);
    Eigen::Index col_offset = 0;
    for (const auto& ff: frame_features) {
        features.middleCols(col_offset, ff.cols()) = ff;
        col_offset += ff.cols();
    }
    features /= std::sqrt(static_cast<double>(frames.size()));

    EnvironmentAtomTypesResult result;
    result.reactive_atoms = findReactiveAtoms(frames, cells);
    std::set<int> reactive_set(result.reactive_atoms.begin(),
                               result.reactive_atoms.end());

    using Role = std::pair<int, bool>;
    std::vector<Role> roles(n_atoms);
    std::set<Role> sorted_roles;
    for (std::size_t i = 0; i < n_atoms; ++i) {
        roles[i] = {numbers[i], reactive_set.count(static_cast<int>(i)) > 0};
        sorted_roles.insert(roles[i]);
    }

    std::map<Role, long long> base_index;
    for (const auto& role: sorted_roles) {
        const auto idx = static_cast<long long>(base_index.size());
        base_index.emplace(role, idx);
    }

    result.types.assign(n_atoms, -1);
    result.base_types.resize(n_atoms);
    for (std::size_t i = 0; i < n_atoms; ++i)
        result.base_types[i] = base_index.at(roles[i]);

    long long next_label = 0;
    for (const auto& role: sorted_roles) {
        std::vector<std::size_t> atoms;
        for (std::size_t i = 0; i < n_atoms; ++i) {
            if (roles[i] == role) atoms.push_back(i);
        }
        const auto m = static_cast<Eigen::Index>(atoms.size());
        Eigen::MatrixXd distances = Eigen::MatrixXd::Zero(m, m);
        for (Eigen::Index a = 0; a < m; ++a) {
            for (Eigen::Index b = a + 1; b < m; ++b) {
                const double d =
                    (features.row(static_cast<Eigen::Index>(
                         atoms[static_cast<std::size_t>(a)])) -
                     features.row(static_cast<Eigen::Index>(
                         atoms[static_cast<std::size_t>(b)])))
                        .norm();
                distances(a, b) = d;
                distances(b, a) = d;
            }
        }
        const double radius = options.threshold.has_value()
                                  ? *options.threshold
                                  : largestGapThreshold(distances);
        const std::vector<int> grouped =
            completeLinkageClasses(distances, radius);
        std::set<int> group_ids(grouped.begin(), grouped.end());
        for (const int group: group_ids) {
            const long long label = next_label++;
            for (std::size_t k = 0; k < atoms.size(); ++k) {
                if (grouped[k] == group) result.types[atoms[k]] = label;
            }
        }
    }

    result.n_environments = static_cast<int>(next_label);
    result.n_base_roles = static_cast<int>(base_index.size());
    return result;
}

}  // namespace gpr::geometry
