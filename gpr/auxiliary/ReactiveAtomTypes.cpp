// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#include "ReactiveAtomTypes.h"

#include <algorithm>
#include <set>
#include <stdexcept>

#include "MinImage.h"

namespace gpr::geometry {

double covalentRadius(int atomic_number)
{
    // Cordero et al. 2008, Å, indexed by atomic number (index 0 unused).
    static const double table[] = {
        0.00, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58,
        1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.70,
        1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22, 1.20,
        1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47,
        1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38, 1.39, 1.40,
        2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94,
        1.92, 1.92, 1.89, 1.90, 1.87, 1.87, 1.75, 1.70, 1.62, 1.51, 1.44,
        1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48, 1.40, 1.50, 1.50, 2.60,
        2.21, 2.15, 2.06, 2.00, 1.96, 1.90, 1.87, 1.80, 1.69};
    constexpr int max_z =
        static_cast<int>(sizeof(table) / sizeof(table[0])) - 1;
    if (atomic_number < 1 || atomic_number > max_z) {
        throw std::invalid_argument("covalent radius: atomic number " +
                                    std::to_string(atomic_number) +
                                    " outside the Cordero table");
    }
    return table[atomic_number];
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
