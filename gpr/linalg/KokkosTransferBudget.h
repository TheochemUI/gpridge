// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <cstddef>
#include <cstdint>

namespace gpr::linalg {

/// Byte layouts of the single host/execution packs used by the resident
/// molecular posterior. The implementation writes these layouts and the
/// transfer tests assert the same sizes, so a pack and its pin cannot drift.
inline constexpr std::size_t kokkosAlign8(std::size_t n)
{
    return (n + std::size_t{7}) & ~std::size_t{7};
}

/// kind: 1 full fit, 2 hyperparameters, 3 query, 4 append tail,
/// 5 curvature direction, 6 Hessian action, 7 target refresh.
struct KokkosPackLayout {
    int kind = 0;
    int n = 0;
    int cols = 0;
    int types = 0;
    int off_rows = 0;
    int off_channels = 0;
    int off_targets = 0;
    int off_noise = 0;
    int off_lengths = 0;
    int off_scalars = 0;
    int off_direction = 0;
    int nbytes = 0;
};

inline KokkosPackLayout kokkosPackLayout(int kind, int n, int cols, int types)
{
    KokkosPackLayout layout;
    layout.kind = kind;
    layout.n = n;
    layout.cols = cols;
    layout.types = types;
    std::size_t at = kokkosAlign8(sizeof(KokkosPackLayout));
    const auto place = [&](int count, std::size_t element, int& offset) {
        offset = static_cast<int>(at);
        at = kokkosAlign8(at + static_cast<std::size_t>(count) * element);
    };
    if (kind == 1 || kind == 3 || kind == 4) {
        place(n * cols, sizeof(double), layout.off_rows);
        place(n, sizeof(int), layout.off_channels);
    }
    if (kind == 1 || kind == 4) {
        place(n, sizeof(double), layout.off_targets);
        place(n, sizeof(double), layout.off_noise);
    }
    if (kind == 7) place(n, sizeof(double), layout.off_targets);
    if (kind == 1 || kind == 2)
        place(types, sizeof(double), layout.off_lengths);
    if (kind == 1 || kind == 2) place(4, sizeof(double), layout.off_scalars);
    if (kind == 5) place(n, sizeof(double), layout.off_direction);
    if (kind == 6) {
        place(cols, sizeof(double), layout.off_rows);
        place(cols, sizeof(double), layout.off_direction);
        place(1, sizeof(double), layout.off_scalars);
    }
    layout.nbytes = static_cast<int>(at);
    return layout;
}

inline constexpr std::size_t kokkosFitScalarBytes()
{
    return 2 * sizeof(double);
}

inline constexpr std::size_t kokkosLooReportBytes()
{
    return sizeof(std::uint64_t) + 6 * sizeof(double);
}

}  // namespace gpr::linalg
