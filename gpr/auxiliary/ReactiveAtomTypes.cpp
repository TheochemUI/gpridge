// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include "ReactiveAtomTypes.h"

#include <algorithm>
#include <numeric>
#include <set>
#include <stdexcept>

#include "CorderoRadii.h"
#include "InternalCoordinates.h"
#include "MinImage.h"

namespace gpr::geometry {

double covalentRadius(int atomic_number)
{
    constexpr int max_z = static_cast<int>(kCorderoRadiusPm.size()) - 1;
    if (atomic_number < 1 || atomic_number > max_z) {
        throw std::invalid_argument("covalent radius: atomic number " +
                                    std::to_string(atomic_number) +
                                    " outside the Cordero table");
    }
    return kCorderoRadiusPm[static_cast<std::size_t>(atomic_number)] / 100.0;
}

std::vector<std::pair<int, int>> covalentBondGraph(
    const Eigen::VectorXd& positions, const std::vector<int>& atomic_numbers,
    const std::array<double, 9>& cell)
{
    const int n = static_cast<int>(atomic_numbers.size());
    if (positions.size() != 3 * static_cast<Eigen::Index>(n)) {
        throw std::invalid_argument(
            "covalent bond graph: positions do not match the atom count");
    }
    const PairBox box(cell);
    std::vector<std::pair<int, int>> bonds;
    for (int a = 0; a < n; ++a) {
        const double ra =
            covalentRadius(atomic_numbers[static_cast<std::size_t>(a)]);
        const Eigen::Vector3d xa = positions.segment<3>(3 * a);
        for (int b = a + 1; b < n; ++b) {
            const double rb =
                covalentRadius(atomic_numbers[static_cast<std::size_t>(b)]);
            const Eigen::Vector3d xb = positions.segment<3>(3 * b);
            const double r = box.displacement(xa, xb).norm();
            if (r < 1.25 * (ra + rb)) bonds.emplace_back(a, b);
        }
    }
    return bonds;
}

std::vector<std::pair<int, int>> connectedBondGraph(
    const Eigen::VectorXd& positions, const std::vector<int>& atomic_numbers,
    const std::array<double, 9>& cell)
{
    std::vector<std::pair<int, int>> bonds =
        covalentBondGraph(positions, atomic_numbers, cell);
    std::vector<int> fragment(atomic_numbers.size());
    std::iota(fragment.begin(), fragment.end(), 0);
    for (const auto& [a, b]: bonds) {
        const int kept = fragment[static_cast<std::size_t>(a)];
        const int joined = fragment[static_cast<std::size_t>(b)];
        std::replace(fragment.begin(), fragment.end(), joined, kept);
    }
    for (const auto& [a, b]: relativeNeighborhoodBondGraph(
             static_cast<int>(atomic_numbers.size()), positions, {}, cell)) {
        if (fragment[static_cast<std::size_t>(a)] !=
            fragment[static_cast<std::size_t>(b)])
            bonds.emplace_back(a, b);
    }
    return bonds;
}

ReactiveAtomTypes assignReactiveAtomTypes(
    const Eigen::VectorXd& reactant, const Eigen::VectorXd& product,
    const std::vector<int>& atomic_numbers, const std::vector<Index_t>& types,
    const std::unordered_map<std::string, Index_t>& atomtypes,
    const std::array<double, 9>& cell)
{
    const int n = static_cast<int>(atomic_numbers.size());
    if (types.size() != atomic_numbers.size() ||
        reactant.size() != 3 * static_cast<Eigen::Index>(n) ||
        product.size() != reactant.size()) {
        throw std::invalid_argument(
            "reactive atom types: reactant, product and types must describe "
            "the same atoms");
    }
    ReactiveAtomTypes out;
    out.types = types;
    out.atomtypes = atomtypes;
    std::vector<std::set<int>> react_nb(static_cast<std::size_t>(n)),
        prod_nb(static_cast<std::size_t>(n));
    for (const auto& [a, b]:
         covalentBondGraph(reactant, atomic_numbers, cell)) {
        react_nb[static_cast<std::size_t>(a)].insert(b);
        react_nb[static_cast<std::size_t>(b)].insert(a);
    }
    for (const auto& [a, b]: covalentBondGraph(product, atomic_numbers, cell)) {
        prod_nb[static_cast<std::size_t>(a)].insert(b);
        prod_nb[static_cast<std::size_t>(b)].insert(a);
    }
    for (int a = 0; a < n; ++a) {
        if (react_nb[static_cast<std::size_t>(a)] ==
            prod_nb[static_cast<std::size_t>(a)])
            continue;
        out.reactive_atoms.push_back(a);
        const std::string name =
            "Z" + std::to_string(atomic_numbers[static_cast<std::size_t>(a)]) +
            "*";
        auto it = out.atomtypes.find(name);
        if (it == out.atomtypes.end()) {
            Index_t next = 0;
            for (const auto& kv: out.atomtypes)
                next = std::max<Index_t>(next, kv.second + 1);
            it = out.atomtypes.emplace(name, next).first;
        }
        out.types[static_cast<std::size_t>(a)] = it->second;
    }
    return out;
}

}  // namespace gpr::geometry
