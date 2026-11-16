// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "TileOrder.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>

namespace gpr {
namespace {

using Digits = std::vector<std::uint8_t>;

std::vector<Eigen::Index> naturalOrder(Eigen::Index count)
{
    std::vector<Eigen::Index> order(static_cast<std::size_t>(count));
    std::iota(order.begin(), order.end(), Eigen::Index{0});
    return order;
}

// Skilling, "Programming the Hilbert curve" (2004): axes to the Hilbert
// transpose, whose interleaved bits are the Hilbert index.
void axesToTranspose(std::vector<std::uint64_t>& x, int bits)
{
    const std::uint64_t m = std::uint64_t{1} << (bits - 1);
    for (std::uint64_t q = m; q > 1; q >>= 1) {
        const std::uint64_t p = q - 1;
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (x[i] & q) {
                x[0] ^= p;
            } else {
                const std::uint64_t t = (x[0] ^ x[i]) & p;
                x[0] ^= t;
                x[i] ^= t;
            }
        }
    }
    for (std::size_t i = 1; i < x.size(); ++i)
        x[i] ^= x[i - 1];
    std::uint64_t t = 0;
    for (std::uint64_t q = m; q > 1; q >>= 1)
        if (x.back() & q) t ^= q - 1;
    for (std::uint64_t& axis: x)
        axis ^= t;
}

Digits interleavedBits(const std::vector<std::uint64_t>& x, int bits)
{
    Digits key;
    key.reserve(x.size() * static_cast<std::size_t>(bits));
    for (int bit = bits - 1; bit >= 0; --bit)
        for (const std::uint64_t axis: x)
            key.push_back(static_cast<std::uint8_t>((axis >> bit) & 1u));
    return key;
}

// n-dimensional Peano curve (Sagan, "Space-Filling Curves", ch. 3). The
// index digit at position p belongs to axis p mod n; the coordinate digit is
// that index digit reflected (t -> 2 - t) when the index digits of the other
// axes before p sum to an odd number. The reflection is an involution, so
// the index digits follow from the coordinate digits in index order.
Digits peanoDigits(const std::vector<std::uint64_t>& x, int trits)
{
    const std::size_t n = x.size();
    std::vector<std::uint64_t> scale(static_cast<std::size_t>(trits), 1);
    for (int level = trits - 2; level >= 0; --level)
        scale[static_cast<std::size_t>(level)] =
            3 * scale[static_cast<std::size_t>(level) + 1];
    Digits key;
    key.reserve(n * static_cast<std::size_t>(trits));
    std::uint64_t total = 0;
    std::vector<std::uint64_t> own(n, 0);
    for (int level = 0; level < trits; ++level) {
        for (std::size_t axis = 0; axis < n; ++axis) {
            const auto a = static_cast<std::uint8_t>(
                (x[axis] / scale[static_cast<std::size_t>(level)]) % 3);
            const bool reflect = ((total - own[axis]) & 1u) != 0;
            const std::uint8_t s = reflect ? static_cast<std::uint8_t>(2 - a)
                                           : a;
            key.push_back(s);
            total += s;
            own[axis] += s;
        }
    }
    return key;
}

int digitsCovering(std::uint64_t largest, std::uint64_t base)
{
    int digits = 0;
    std::uint64_t reach = 1;
    while (reach <= largest) {
        ++digits;
        if (reach > std::numeric_limits<std::uint64_t>::max() / base)
            return digits;
        reach *= base;
    }
    return digits;
}

}  // namespace

const char* tileOrderCurveName(TileOrderCurve curve) noexcept
{
    switch (curve) {
    case TileOrderCurve::Natural:
        return "natural";
    case TileOrderCurve::Hilbert:
        return "hilbert";
    case TileOrderCurve::Morton:
        return "morton";
    case TileOrderCurve::Peano:
        return "peano";
    }
    return "natural";
}

bool parseTileOrderCurve(const std::string& name, TileOrderCurve& curve)
{
    for (const TileOrderCurve candidate:
         {TileOrderCurve::Natural, TileOrderCurve::Hilbert,
          TileOrderCurve::Morton, TileOrderCurve::Peano}) {
        if (name == tileOrderCurveName(candidate)) {
            curve = candidate;
            return true;
        }
    }
    return false;
}

std::vector<Eigen::Index> spaceFillingOrder(const Eigen::MatrixXd& points,
                                            TileOrderCurve curve)
{
    const Eigen::Index count = points.rows();
    const Eigen::Index dim = points.cols();
    if (curve == TileOrderCurve::Natural || count < 2 || dim == 0 ||
        !points.allFinite())
        return naturalOrder(count);

    const Eigen::RowVectorXd lo = points.colwise().minCoeff();
    std::vector<std::vector<std::uint64_t>> cells(
        static_cast<std::size_t>(count),
        std::vector<std::uint64_t>(static_cast<std::size_t>(dim)));
    const double representable =
        static_cast<double>(std::numeric_limits<std::uint64_t>::max());
    std::uint64_t largest = 0;
    for (Eigen::Index i = 0; i < count; ++i) {
        for (Eigen::Index d = 0; d < dim; ++d) {
            const double offset = std::floor(points(i, d) - lo(d));
            if (!(offset < representable)) return naturalOrder(count);
            const auto cell = static_cast<std::uint64_t>(offset);
            cells[static_cast<std::size_t>(i)][static_cast<std::size_t>(d)] =
                cell;
            largest = std::max(largest, cell);
        }
    }

    const std::uint64_t base = curve == TileOrderCurve::Peano ? 3 : 2;
    const int depth = digitsCovering(largest, base);
    if (depth == 0) return naturalOrder(count);

    std::vector<Digits> keys(static_cast<std::size_t>(count));
    for (Eigen::Index i = 0; i < count; ++i) {
        auto& x = cells[static_cast<std::size_t>(i)];
        auto& key = keys[static_cast<std::size_t>(i)];
        switch (curve) {
        case TileOrderCurve::Hilbert:
            axesToTranspose(x, depth);
            key = interleavedBits(x, depth);
            break;
        case TileOrderCurve::Morton:
            key = interleavedBits(x, depth);
            break;
        case TileOrderCurve::Peano:
            key = peanoDigits(x, depth);
            break;
        case TileOrderCurve::Natural:
            break;
        }
    }
    std::vector<Eigen::Index> order = naturalOrder(count);
    std::stable_sort(order.begin(), order.end(),
                     [&](Eigen::Index a, Eigen::Index b) {
                         return keys[static_cast<std::size_t>(a)] <
                                keys[static_cast<std::size_t>(b)];
                     });
    return order;
}

}  // namespace gpr
