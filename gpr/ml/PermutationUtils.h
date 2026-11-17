// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_PERMUTATIONUTILS_H_
#define GPR_ML_PERMUTATIONUTILS_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../../data_types/EigenHelpers.h"

namespace gpr {

namespace detail {

struct ObservationChannelBlock {
    Index_t channel;
    Eigen::Index start;
    Eigen::Index count;
};

inline bool validObservationChannel(double value)
{
    return std::isfinite(value) && value >= 0.0 &&
           value <= std::numeric_limits<Index_t>::max() &&
           value == std::floor(value);
}

inline Eigen::Index storedObservationChannelCount(
    const Eigen::VectorXd& indices)
{
    if (indices.size() == 0) return 0;
    std::vector<double> channels(indices.data(),
                                 indices.data() + indices.size());
    if (std::any_of(channels.begin(), channels.end(), [](double value) {
            return !validObservationChannel(value);
        }))
        throw std::invalid_argument("observation channel index is invalid");
    std::sort(channels.begin(), channels.end());
    return std::unique(channels.begin(), channels.end()) - channels.begin();
}

class ObservationChannelLayout {
public:
    explicit ObservationChannelLayout(const Eigen::VectorXd& indices)
        : rows_(indices.size())
    {
        for (Eigen::Index row = 0; row < indices.size(); ++row) {
            const double value = indices(row);
            if (!validObservationChannel(value) ||
                (!blocks_.empty() && value < blocks_.back().channel)) {
                valid_ = false;
                blocks_.clear();
                return;
            }
            const auto channel = static_cast<Index_t>(value);
            if (blocks_.empty() || channel != blocks_.back().channel)
                blocks_.push_back({channel, row, 1});
            else
                ++blocks_.back().count;
        }
        if (!blocks_.empty()) {
            rows_per_channel_ = blocks_.front().count;
            for (const auto& block: blocks_)
                if (block.count != rows_per_channel_) {
                    rows_per_channel_ = 0;
                    break;
                }
        }
    }

    bool valid() const
    {
        return valid_;
    }
    Eigen::Index channelCount() const
    {
        return blocks_.size();
    }
    Eigen::Index rowsPerChannel() const
    {
        return rows_per_channel_;
    }

    ObservationChannelBlock block(Index_t channel) const
    {
        if (!valid_)
            throw std::invalid_argument(
                "observation channels must be grouped in order");
        const auto found = find(channel);
        return found != blocks_.end() && found->channel == channel
                   ? *found
                   : ObservationChannelBlock{channel, rows_, 0};
    }

    Eigen::Index ordinal(Index_t channel) const
    {
        const auto found = find(channel);
        return found != blocks_.end() && found->channel == channel
                   ? found - blocks_.begin()
                   : -1;
    }

    bool completeCartesian(Eigen::Index dimensions) const
    {
        if (!valid_ || rows_per_channel_ <= 0 || dimensions < 0 ||
            channelCount() != dimensions + 1)
            return false;
        for (Eigen::Index channel = 0; channel < channelCount(); ++channel)
            if (blocks_[channel].channel != channel) return false;
        return true;
    }

    bool repeatsCoordinates(const EigenMatrix& rows,
                            Eigen::Index dimensions) const
    {
        if (!valid_ || rows.rows() != rows_ || rows_per_channel_ <= 0 ||
            dimensions <= 0 || rows.cols() < dimensions)
            return false;
        for (const auto& block: blocks_)
            if (!(rows.block(block.start, 0, block.count, dimensions).array() ==
                  rows.block(0, 0, block.count, dimensions).array())
                     .all())
                return false;
        return true;
    }

private:
    std::vector<ObservationChannelBlock>::const_iterator find(
        Index_t channel) const
    {
        return std::lower_bound(blocks_.begin(), blocks_.end(), channel,
                                [](const auto& block, Index_t value) {
                                    return block.channel < value;
                                });
    }

    Eigen::Index rows_;
    std::vector<ObservationChannelBlock> blocks_;
    Eigen::Index rows_per_channel_ = 0;
    bool valid_ = true;
};

}  // namespace detail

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

    for (Index_t group: groups) {
        for (Index_t i = 0; i < n; ++i) {
            if (static_cast<Index_t>(ind_Ddim(i)) == group) p.perm.push_back(i);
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

    const detail::ObservationChannelLayout channels(ind_Ddim);
    const Index_t n_blocks = static_cast<Index_t>(channels.channelCount());
    const Index_t block_rows = static_cast<Index_t>(channels.rowsPerChannel());

    // A tile contains one row from each stored channel. Unequal channel
    // counts have no rectangular observation-tiled representation.
    if (!channels.valid() || block_rows == 0) {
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

namespace {

// output(i, j) = input(row_of[i], row_of[j]), written down each column.
// Column-major storage makes that write contiguous. The loaded values are
// the same doubles the scalar index loop stores.
inline EigenMatrix gatherSymmetric(const EigenMatrix& input,
                                   const Index_t* row_of, Index_t n)
{
    EigenMatrix output(n, n);
    if (n == 0) return output;
    const double* in = input.data();
    const Eigen::Index ld = input.rows();
    double* out = output.data();
    for (Index_t j = 0; j < n; ++j) {
        const double* src =
            in + static_cast<std::ptrdiff_t>(row_of[j]) * ld;
        double* dst = out + static_cast<std::ptrdiff_t>(j) * n;
        for (Index_t i = 0; i < n; ++i)
            dst[i] = src[row_of[i]];
    }
    return output;
}

}  // namespace

inline EigenMatrix permuteSymmetricMatrix(const EigenMatrix& input,
                                          const StructuredPermutation& p)
{
    const Index_t n = static_cast<Index_t>(p.perm.size());
    if (input.rows() == n && input.cols() == n)
        return gatherSymmetric(input, p.perm.data(), n);
    EigenMatrix output(input.rows(), input.cols());
    for (Index_t i = 0; i < n; ++i)
        for (Index_t j = 0; j < n; ++j)
            output(i, j) = input(p.perm[i], p.perm[j]);
    return output;
}

inline EigenMatrix unpermuteSymmetricMatrix(const EigenMatrix& input,
                                            const StructuredPermutation& p)
{
    const Index_t n = static_cast<Index_t>(p.perm.size());
    // output(perm[i], perm[j]) = input(i, j) is output(a, b) = input(inv[a], inv[b]).
    if (input.rows() == n && input.cols() == n) {
        if (p.inv_perm.size() == p.perm.size())
            return gatherSymmetric(input, p.inv_perm.data(), n);
        std::vector<Index_t> inv(static_cast<std::size_t>(n));
        for (Index_t i = 0; i < n; ++i)
            inv[static_cast<std::size_t>(p.perm[i])] = i;
        return gatherSymmetric(input, inv.data(), n);
    }
    EigenMatrix output(input.rows(), input.cols());
    for (Index_t i = 0; i < n; ++i)
        for (Index_t j = 0; j < n; ++j)
            output(p.perm[i], p.perm[j]) = input(i, j);
    return output;
}

}  // namespace gpr

#endif  // GPR_ML_PERMUTATIONUTILS_H_
