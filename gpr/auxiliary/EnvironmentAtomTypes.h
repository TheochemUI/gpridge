// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_AUXILIARY_ENVIRONMENTATOMTYPES_H_
#define GPR_AUXILIARY_ENVIRONMENTATOMTYPES_H_

#include <Eigen/Dense>
#include <array>
#include <optional>
#include <string_view>
#include <vector>

namespace gpr::geometry {

/// @brief In-process atomic environment descriptor used to assign fixed GP
/// atom types from endpoint geometries.
enum class EnvironmentDescriptorKind {
    Knn,
    Soap,
    Ace,
    KnnSoap,
    KnnAce,
};

/// @brief One Cartesian geometry frame supplying positions, elements, and
/// optional periodic cell vectors for environment-type assignment.
struct EnvironmentFrame {
    Eigen::VectorXd positions;
    std::vector<int> atomic_numbers;
    std::array<double, 9> cell{};
    std::array<bool, 3> periodic{false, false, false};
};

/// @brief Options controlling in-process environment-label assignment.
struct EnvironmentAtomTypesOptions {
    EnvironmentDescriptorKind descriptor = EnvironmentDescriptorKind::KnnSoap;
    double cutoff = 4.0;
    int neighbors = 4;
    std::optional<double> threshold;
};

/// @brief Deterministic atom environment classes and base element-role ties.
struct EnvironmentAtomTypesResult {
    std::vector<long long> types;
    std::vector<long long> base_types;
    std::vector<int> reactive_atoms;
    int n_environments = 0;
    int n_base_roles = 0;
};

/// @brief Parse an in-process environment descriptor spec (`knn`, `soap`,
/// `ace`, `knn+soap`, `knn+ace`, optionally prefixed by `rgdesc:`).
[[nodiscard]] bool tryParseEnvironmentDescriptorSpec(
    std::string_view spec, EnvironmentDescriptorKind& kind) noexcept;

/// @brief Return true when @p spec carries the explicit `rgdesc:` descriptor
/// prefix.
[[nodiscard]] bool hasExplicitRgdescDescriptorPrefix(
    std::string_view spec) noexcept;

/// @brief Return true when @p path_or_spec should be resolved as an in-process
/// descriptor rather than a type file on disk.
[[nodiscard]] bool isInProcessEnvironmentTypesSpec(
    std::string_view path_or_spec);

/// @brief Canonical short name for @p kind.
[[nodiscard]] std::string_view environmentDescriptorName(
    EnvironmentDescriptorKind kind) noexcept;

/// @brief Complete-linkage radius from the widest separating gap in the sorted
/// pairwise distances, matching `scripts/gp_environment_types.py`.
[[nodiscard]] double largestGapThreshold(const Eigen::MatrixXd& distances);

/// @brief Deterministic complete-linkage clustering at maximum cluster
/// diameter @p threshold.
[[nodiscard]] std::vector<int> completeLinkageClasses(
    const Eigen::MatrixXd& distances, double threshold);

/// @brief Compute deterministic fixed GP environment types and base role ties
/// in-process from one or more endpoint frames using C++-native kNN radial and
/// `rgdesc` SOAP/ACE descriptors.
[[nodiscard]] EnvironmentAtomTypesResult assignEnvironmentAtomTypes(
    const std::vector<EnvironmentFrame>& frames,
    const EnvironmentAtomTypesOptions& options = {});

}  // namespace gpr::geometry

#endif  // GPR_AUXILIARY_ENVIRONMENTATOMTYPES_H_
