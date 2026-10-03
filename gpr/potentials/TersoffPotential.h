// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file TersoffPotential.h
 * @brief Tersoff bond-order energy for Si-O, with the Munetoh parameter set.
 *
 * Pair term V_ij = f_c(r_ij) [A exp(-lambda1 r_ij) - b_ij B exp(-lambda2
 * r_ij)]. The bond order uses the central atom's three-body parameters and
 * zeta_ij = sum_k f_c(r_ik) g(theta_ijk), with
 * g = 1 + c^2/d^2 - c^2 / (d^2 + (h - cos theta)^2).
 * The total energy is one half of the directed pair sum. Forces are the
 * negative central-difference gradient of that energy.
 *
 * Parameter values follow S. Munetoh, T. Motooka, K. Moriguchi, and
 * A. Shintani, Comput. Mater. Sci. 39, 334 (2007).
 */

#ifndef GPR_POTENTIALS_TERSOFF_POTENTIAL_H_
#define GPR_POTENTIALS_TERSOFF_POTENTIAL_H_

#include <cmath>
#include <stdexcept>
#include <vector>

namespace gpr {
namespace potentials {

enum class TersoffElement { Silicon, Oxygen };

struct TersoffPairParameters {
    double A = 0.0;
    double B = 0.0;
    double lambda1 = 0.0;
    double lambda2 = 0.0;
    double R1 = 0.0;
    double R2 = 0.0;
};

struct TersoffAngleParameters {
    double c = 0.0;
    double d = 0.0;
    double h = 0.0;
    double n = 0.0;
    double beta = 0.0;
};

struct TersoffParameters {
    TersoffPairParameters silicon_silicon;
    TersoffPairParameters silicon_oxygen;
    TersoffPairParameters oxygen_oxygen;
    TersoffAngleParameters silicon;
    TersoffAngleParameters oxygen;
};

struct TersoffAtoms {
    std::vector<TersoffElement> elements;
    /// Flat Cartesian coordinates, angstrom, size 3 * elements.size().
    std::vector<double> positions;
};

inline TersoffParameters munetohTersoffParameters()
{
    TersoffParameters parameters;
    parameters.silicon_silicon = {1.8308e3, 4.7118e2, 2.4799, 1.7322, 2.5, 2.8};
    parameters.silicon_oxygen = {1.8565e3, 3.7869e2, 3.3255,
                                 2.0446,   2.06,     2.37};
    parameters.oxygen_oxygen = {1.88255e3, 2.28787e2, 4.17108,
                                2.35692,   1.7,       2.0};
    parameters.silicon = {1.0039e5, 1.6217e1, -0.59825, 7.8734e-1, 1.1e-6};
    parameters.oxygen = {6.46921e4, 4.11127, -8.45922e-1, 1.04968, 1.1632e-7};
    return parameters;
}

inline double tersoffCutoff(double distance, double R1, double R2)
{
    if (distance < R1) return 1.0;
    if (!(distance < R2) || !(R2 > R1)) return 0.0;
    const double argument = M_PI * (distance - R1) / (R2 - R1);
    return 0.5 + 0.5 * std::cos(argument);
}

inline const TersoffPairParameters& tersoffPair(const TersoffParameters& p,
                                                TersoffElement left,
                                                TersoffElement right)
{
    if (left == right) {
        return left == TersoffElement::Silicon ? p.silicon_silicon
                                               : p.oxygen_oxygen;
    }
    return p.silicon_oxygen;
}

inline const TersoffAngleParameters& tersoffAngle(const TersoffParameters& p,
                                                  TersoffElement element)
{
    return element == TersoffElement::Silicon ? p.silicon : p.oxygen;
}

inline double tersoffBondOrder(double zeta, const TersoffAngleParameters& angle)
{
    if (!(zeta > 0.0)) return 1.0;
    if (!(angle.n > 0.0) || !(angle.beta > 0.0)) return 1.0;
    const double product = std::pow(angle.beta * zeta, angle.n);
    return std::pow(1.0 + product, -0.5 / angle.n);
}

inline double tersoffAngleWeight(double cosine,
                                 const TersoffAngleParameters& angle)
{
    const double c2 = angle.c * angle.c;
    const double d2 = angle.d * angle.d;
    const double offset = angle.h - cosine;
    return 1.0 + c2 / d2 - c2 / (d2 + offset * offset);
}

inline double tersoffEnergy(const TersoffParameters& parameters,
                            const TersoffAtoms& atoms)
{
    const int n = static_cast<int>(atoms.elements.size());
    if (static_cast<int>(atoms.positions.size()) != 3 * n) {
        throw std::invalid_argument("Tersoff coordinates do not match atoms");
    }
    const double* r = atoms.positions.data();
    double energy = 0.0;
    for (int i = 0; i < n; ++i) {
        const TersoffAngleParameters& angle = tersoffAngle(
            parameters, atoms.elements[static_cast<std::size_t>(i)]);
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            const double dx = r[3 * j] - r[3 * i];
            const double dy = r[3 * j + 1] - r[3 * i + 1];
            const double dz = r[3 * j + 2] - r[3 * i + 2];
            const double rij = std::sqrt(dx * dx + dy * dy + dz * dz);
            const TersoffPairParameters& pair = tersoffPair(
                parameters, atoms.elements[static_cast<std::size_t>(i)],
                atoms.elements[static_cast<std::size_t>(j)]);
            const double fc_ij = tersoffCutoff(rij, pair.R1, pair.R2);
            if (fc_ij == 0.0 || !(rij > 0.0)) continue;
            double zeta = 0.0;
            for (int k = 0; k < n; ++k) {
                if (k == i || k == j) continue;
                const double ekx = r[3 * k] - r[3 * i];
                const double eky = r[3 * k + 1] - r[3 * i + 1];
                const double ekz = r[3 * k + 2] - r[3 * i + 2];
                const double rik = std::sqrt(ekx * ekx + eky * eky + ekz * ekz);
                const TersoffPairParameters& pair_ik = tersoffPair(
                    parameters, atoms.elements[static_cast<std::size_t>(i)],
                    atoms.elements[static_cast<std::size_t>(k)]);
                const double fc_ik = tersoffCutoff(rik, pair_ik.R1, pair_ik.R2);
                if (fc_ik == 0.0 || !(rik > 0.0)) continue;
                double cosine = (dx * ekx + dy * eky + dz * ekz) / (rij * rik);
                cosine = std::min(1.0, std::max(-1.0, cosine));
                zeta += fc_ik * tersoffAngleWeight(cosine, angle);
            }
            const double bond = tersoffBondOrder(zeta, angle);
            const double repulsive = pair.A * std::exp(-pair.lambda1 * rij);
            const double attractive = pair.B * std::exp(-pair.lambda2 * rij);
            energy += 0.5 * fc_ij * (repulsive - bond * attractive);
        }
    }
    return energy;
}

/// Negative central-difference gradient, eV/angstrom. Step is in angstrom.
inline std::vector<double> tersoffForces(const TersoffParameters& parameters,
                                         const TersoffAtoms& atoms,
                                         double step = 1e-5)
{
    if (!(step > 0.0)) {
        throw std::invalid_argument("Tersoff force step must be positive");
    }
    TersoffAtoms shifted = atoms;
    std::vector<double> forces(atoms.positions.size(), 0.0);
    for (std::size_t coordinate = 0; coordinate < shifted.positions.size();
         ++coordinate) {
        shifted.positions[coordinate] += step;
        const double ahead = tersoffEnergy(parameters, shifted);
        shifted.positions[coordinate] -= 2.0 * step;
        const double behind = tersoffEnergy(parameters, shifted);
        shifted.positions[coordinate] += step;
        forces[coordinate] = -(ahead - behind) / (2.0 * step);
    }
    return forces;
}

}  // namespace potentials
}  // namespace gpr

#endif  // GPR_POTENTIALS_TERSOFF_POTENTIAL_H_
