// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_PERMUTATIONUTILS_H_
#define GPR_ML_PERMUTATIONUTILS_H_

#include <algorithm>
#include <vector>

#include "../../data_types/EigenHelpers.h"

namespace gpr {

struct StructuredPermutation {
    std::vector<Index_t> perm;
    std::vector<Index_t> inv_perm;
};

inline StructuredPermutation buildStructuredPermutation(
    const Eigen::VectorXd& ind_Ddim)
{
    StructuredPermutation p;
    const Index_t n = static_cast<Index_t>(ind_Ddim.size());
    p.perm.reserve(n);
    p.inv_perm.resize(n, -1);

    std::vector<Index_t> groups;
    groups.reserve(n);
    for (Index_t i = 0; i < n; ++i) {
        const Index_t value = static_cast<Index_t>(ind_Ddim(i));
        if (std::find(groups.begin(), groups.end(), value) == groups.end())
            groups.push_back(value);
    }
    std::sort(groups.begin(), groups.end());

    for (Index_t group : groups) {
        for (Index_t i = 0; i < n; ++i) {
            if (static_cast<Index_t>(ind_Ddim(i)) == group)
                p.perm.push_back(i);
        }
    }

    for (Index_t i = 0; i < n; ++i)
        p.inv_perm[p.perm[i]] = i;

    return p;
}

inline StructuredPermutation buildObservationTiledPermutation(
    const Eigen::VectorXd& ind_Ddim)
{
    StructuredPermutation p;
    const Index_t n = static_cast<Index_t>(ind_Ddim.size());
    p.perm.reserve(n);
    p.inv_perm.resize(n, -1);

    if (n == 0) return p;

    const Index_t n_blocks = static_cast<Index_t>(ind_Ddim.maxCoeff()) + 1;
    const Index_t block_rows = n / n_blocks;

    // Structural invariant: ind_Ddim is the augmented training-row index
    // vector, so n = n_obs * (D + 1) and is exactly divisible by
    // n_blocks = D + 1. If the caller passes a malformed vector
    // (n % n_blocks != 0) the inner-loop count truncates and the
    // subsequent inv_perm fill reads beyond p.perm; return an empty
    // permutation so the caller's permute*/unpermute* path falls back
    // to identity instead of touching uninitialised inv_perm slots.
    if (block_rows * n_blocks != n) {
        p.perm.clear();
        p.inv_perm.assign(static_cast<size_t>(n), -1);
        return p;
    }

    for (Index_t row = 0; row < block_rows; ++row) {
        for (Index_t block = 0; block < n_blocks; ++block) {
            p.perm.push_back(block * block_rows + row);
        }
    }

    for (Index_t i = 0; i < n; ++i)
        p.inv_perm[p.perm[i]] = i;

    return p;
}

inline Eigen::VectorXd permuteVector(const Eigen::VectorXd& input,
                                     const StructuredPermutation& p)
{
    Eigen::VectorXd output(input.size());
    for (Index_t i = 0; i < static_cast<Index_t>(p.perm.size()); ++i)
        output(i) = input(p.perm[i]);
    return output;
}

inline Eigen::VectorXd unpermuteVector(const Eigen::VectorXd& input,
                                       const StructuredPermutation& p)
{
    Eigen::VectorXd output(input.size());
    for (Index_t i = 0; i < static_cast<Index_t>(p.perm.size()); ++i)
        output(p.perm[i]) = input(i);
    return output;
}

inline EigenMatrix permuteMatrixRows(const EigenMatrix& input,
                                     const StructuredPermutation& p)
{
    EigenMatrix output(input.rows(), input.cols());
    for (Index_t i = 0; i < static_cast<Index_t>(p.perm.size()); ++i)
        output.row(i) = input.row(p.perm[i]);
    return output;
}

inline EigenMatrix unpermuteMatrixRows(const EigenMatrix& input,
                                       const StructuredPermutation& p)
{
    EigenMatrix output(input.rows(), input.cols());
    for (Index_t i = 0; i < static_cast<Index_t>(p.perm.size()); ++i)
        output.row(p.perm[i]) = input.row(i);
    return output;
}

inline EigenMatrix permuteSymmetricMatrix(const EigenMatrix& input,
                                          const StructuredPermutation& p)
{
    EigenMatrix output(input.rows(), input.cols());
    for (Index_t i = 0; i < static_cast<Index_t>(p.perm.size()); ++i) {
        for (Index_t j = 0; j < static_cast<Index_t>(p.perm.size()); ++j) {
            output(i, j) = input(p.perm[i], p.perm[j]);
        }
    }
    return output;
}

inline EigenMatrix unpermuteSymmetricMatrix(const EigenMatrix& input,
                                            const StructuredPermutation& p)
{
    EigenMatrix output(input.rows(), input.cols());
    for (Index_t i = 0; i < static_cast<Index_t>(p.perm.size()); ++i) {
        for (Index_t j = 0; j < static_cast<Index_t>(p.perm.size()); ++j) {
            output(p.perm[i], p.perm[j]) = input(i, j);
        }
    }
    return output;
}

}  // namespace gpr

#endif  // GPR_ML_PERMUTATIONUTILS_H_
