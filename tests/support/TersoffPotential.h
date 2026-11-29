// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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
 * exact negative gradient of that energy: forward-mode Eigen AutoDiff
 * differentiates each bond term in (r_ij, zeta) and each angle term in
 * (r_ij, r_ik), and zeta carries the chain rule between them, so a force
 * costs a fixed multiple of one energy evaluation.
 *
 * Test support only; it is not part of the library or its installed
 * headers. rgpot's Tersoff is the Si-C parameterization, not this Si-O one.
 *
 * Parameter values follow S. Munetoh, T. Motooka, K. Moriguchi, and
 * A. Shintani, Comput. Mater. Sci. 39, 334 (2007).
 */

#ifndef GPR_POTENTIALS_TERSOFF_POTENTIAL_H_
#define GPR_POTENTIALS_TERSOFF_POTENTIAL_H_

#include <Eigen/Core>
#include <cmath>
#include <stdexcept>
#include <unsupported/Eigen/AutoDiff>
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

inline double tersoffValue(double x)
{
    return x;
}

template <typename Derivatives>
double tersoffValue(const Eigen::AutoDiffScalar<Derivatives>& x)
{
    return x.value();
}

template <typename Real>
Real tersoffCutoff(const Real& distance, double R1, double R2)
{
    using std::cos;
    if (tersoffValue(distance) < R1) return Real(1.0);
    if (!(tersoffValue(distance) < R2) || !(R2 > R1)) return Real(0.0);
    const Real argument = M_PI * (distance - R1) / (R2 - R1);
    return 0.5 + 0.5 * cos(argument);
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

template <typename Real>
Real tersoffBondOrder(const Real& zeta, const TersoffAngleParameters& angle)
{
    using std::pow;
    if (!(tersoffValue(zeta) > 0.0)) return Real(1.0);
    if (!(angle.n > 0.0) || !(angle.beta > 0.0)) return Real(1.0);
    const Real product = pow(angle.beta * zeta, angle.n);
    return pow(1.0 + product, -0.5 / angle.n);
}

template <typename Real>
Real tersoffAngleWeight(const Real& cosine, const TersoffAngleParameters& angle)
{
    const double c2 = angle.c * angle.c;
    const double d2 = angle.d * angle.d;
    const Real offset = angle.h - cosine;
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

/// Exact negative gradient of tersoffEnergy, eV/angstrom.
///
/// Each directed bond (i, j) is differentiated in its own variables: the
/// angle terms f_c(r_ik) g(theta_ijk) in (r_ij, r_ik) and the bond term in
/// (r_ij, zeta_ij). The zeta derivative carries the bond term into every
/// angle term, so no displaced energy is evaluated. The clamp of cos theta
/// and the cutoff branches are differentiated piecewise, as the energy is.
inline std::vector<double> tersoffForces(const TersoffParameters& parameters,
                                         const TersoffAtoms& atoms)
{
    using AngleReal = Eigen::AutoDiffScalar<Eigen::Matrix<double, 6, 1>>;
    using BondReal = Eigen::AutoDiffScalar<Eigen::Matrix<double, 4, 1>>;
    using std::exp;
    using std::sqrt;
    const int n = static_cast<int>(atoms.elements.size());
    if (static_cast<int>(atoms.positions.size()) != 3 * n) {
        throw std::invalid_argument("Tersoff coordinates do not match atoms");
    }
    const double* r = atoms.positions.data();
    std::vector<double> forces(atoms.positions.size(), 0.0);
    std::vector<double> zeta_by_k(3 * static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        const TersoffAngleParameters& angle = tersoffAngle(
            parameters, atoms.elements[static_cast<std::size_t>(i)]);
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            const TersoffPairParameters& pair = tersoffPair(
                parameters, atoms.elements[static_cast<std::size_t>(i)],
                atoms.elements[static_cast<std::size_t>(j)]);
            const double ex = r[3 * j] - r[3 * i];
            const double ey = r[3 * j + 1] - r[3 * i + 1];
            const double ez = r[3 * j + 2] - r[3 * i + 2];
            const double rij_value = std::sqrt(ex * ex + ey * ey + ez * ez);
            if (tersoffCutoff(rij_value, pair.R1, pair.R2) == 0.0 ||
                !(rij_value > 0.0))
                continue;

            double zeta = 0.0;
            Eigen::Vector3d zeta_by_ij = Eigen::Vector3d::Zero();
            std::fill(zeta_by_k.begin(), zeta_by_k.end(), 0.0);
            for (int k = 0; k < n; ++k) {
                if (k == i || k == j) continue;
                const double kx = r[3 * k] - r[3 * i];
                const double ky = r[3 * k + 1] - r[3 * i + 1];
                const double kz = r[3 * k + 2] - r[3 * i + 2];
                const TersoffPairParameters& pair_ik = tersoffPair(
                    parameters, atoms.elements[static_cast<std::size_t>(i)],
                    atoms.elements[static_cast<std::size_t>(k)]);
                const double rik_value = std::sqrt(kx * kx + ky * ky + kz * kz);
                if (tersoffCutoff(rik_value, pair_ik.R1, pair_ik.R2) == 0.0 ||
                    !(rik_value > 0.0))
                    continue;
                const AngleReal dx(ex, 6, 0), dy(ey, 6, 1), dz(ez, 6, 2);
                const AngleReal fx(kx, 6, 3), fy(ky, 6, 4), fz(kz, 6, 5);
                const AngleReal rij = sqrt(dx * dx + dy * dy + dz * dz);
                const AngleReal rik = sqrt(fx * fx + fy * fy + fz * fz);
                AngleReal cosine = (dx * fx + dy * fy + dz * fz) / (rij * rik);
                if (cosine.value() > 1.0) cosine = AngleReal(1.0);
                if (cosine.value() < -1.0) cosine = AngleReal(-1.0);
                const AngleReal term =
                    tersoffCutoff(rik, pair_ik.R1, pair_ik.R2) *
                    tersoffAngleWeight(cosine, angle);
                zeta += term.value();
                zeta_by_ij += term.derivatives().head<3>();
                for (int c = 0; c < 3; ++c)
                    zeta_by_k[3 * static_cast<std::size_t>(k) +
                              static_cast<std::size_t>(c)] =
                        term.derivatives()(3 + c);
            }

            const BondReal dx(ex, 4, 0), dy(ey, 4, 1), dz(ez, 4, 2);
            const BondReal zeta_variable(zeta, 4, 3);
            const BondReal rij = sqrt(dx * dx + dy * dy + dz * dz);
            const BondReal bond = tersoffBondOrder(zeta_variable, angle);
            const BondReal energy = 0.5 * tersoffCutoff(rij, pair.R1, pair.R2) *
                                    (pair.A * exp(-pair.lambda1 * rij) -
                                     bond * pair.B * exp(-pair.lambda2 * rij));
            const double by_zeta = energy.derivatives()(3);
            // d/d(r_j - r_i) acts on j with + and on i with -.
            for (int c = 0; c < 3; ++c) {
                const double by_ij =
                    energy.derivatives()(c) + by_zeta * zeta_by_ij(c);
                forces[3 * static_cast<std::size_t>(j) +
                       static_cast<std::size_t>(c)] -= by_ij;
                forces[3 * static_cast<std::size_t>(i) +
                       static_cast<std::size_t>(c)] += by_ij;
            }
            if (by_zeta == 0.0) continue;
            for (int k = 0; k < n; ++k) {
                if (k == i || k == j) continue;
                for (int c = 0; c < 3; ++c) {
                    const double by_ik =
                        by_zeta * zeta_by_k[3 * static_cast<std::size_t>(k) +
                                            static_cast<std::size_t>(c)];
                    forces[3 * static_cast<std::size_t>(k) +
                           static_cast<std::size_t>(c)] -= by_ik;
                    forces[3 * static_cast<std::size_t>(i) +
                           static_cast<std::size_t>(c)] += by_ik;
                }
            }
        }
    }
    return forces;
}

}  // namespace potentials
}  // namespace gpr

#endif  // GPR_POTENTIALS_TERSOFF_POTENTIAL_H_
