// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/MolecularRingRate.h"
using namespace gpr::quantum;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool value, const char* reason) {
            ++checks;
            if (!value) throw std::runtime_error(reason);
        };
        const Vector x = (Vector(9) << 0, 0, 0, 1, 0, 0, 0, 1, 0).finished();
        const Vector masses = Vector::Ones(9);
        const auto rigid = molecularRigidModes(x, masses),
                   internal = molecularInternalBasis(x, masses);
        check(rigid.cols() == 6 && internal.cols() == 3,
              "Nonlinear triatomic rigid/internal rank");
        check(
            (rigid.transpose() * rigid - Matrix::Identity(6, 6)).norm() < 1e-13,
            "Rigid molecular modes must be orthonormal");
        check(
            (internal.transpose() * internal - Matrix::Identity(3, 3)).norm() <
                1e-13,
            "Internal molecular basis must be orthonormal");
        check((rigid.transpose() * internal).norm() < 1e-13,
              "Internal modes must exclude global rigid motion");
        const double exactLog = std::log(4. / 9.);
        check(std::abs(molecularLogInertiaDeterminant(x, masses) - exactLog) <
                  1e-13,
              "Independent triatomic inertia determinant");
        const Eigen::Matrix3d rotation =
            Eigen::AngleAxisd(.7, Eigen::Vector3d(1, 2, 3).normalized())
                .toRotationMatrix();
        Vector transformed(9);
        for (int atom = 0; atom < 3; ++atom)
            transformed.segment<3>(3 * atom) =
                rotation * x.segment<3>(3 * atom) + Eigen::Vector3d(7, -4, 2);
        check(std::abs(molecularLogInertiaDeterminant(transformed, masses) -
                       exactLog) < 1e-12,
              "Inertia must be frame independent");
        check(std::abs(molecularLogInertiaDeterminant(Vector(2 * x), masses) -
                       exactLog - 6 * std::log(2.)) < 1e-12,
              "Coordinate scaling has degree six");
        check(std::abs(molecularLogInertiaDeterminant(x, Vector(3 * masses)) -
                       exactLog - 3 * std::log(3.)) < 1e-12,
              "Mass scaling has degree three");
        const Vector spectrum = (Vector(3) << -1, 4, 9).finished();
        const double expected =
            -std::log(2 * std::sinh(1.)) - std::log(2 * std::sinh(1.5));
        check(std::abs(molecularLogTstVibrationalPartition(spectrum, 2., .5) -
                       expected) < 1e-14,
              "Independent quantum TST oscillator partition");
        check(
            std::abs(molecularLogTstVibrationalPartition(spectrum, 10000., .5) +
                     12500.) < 1e-10,
            "Low-temperature TST partition must avoid overflow");
        const Vector positive = (Vector(2) << 1., 4.).finished();
        for (std::size_t nodes: {4, 8, 16})
            for (double beta: {2., 1000.}) {
                const double factor = beta * .5 / nodes;
                double independent = 0;
                for (double curvature: positive)
                    for (std::size_t k = 0; k < nodes; ++k) {
                        const double spring =
                            2 * std::sin(std::acos(-1.) * k / nodes) / factor;
                        independent -= std::log(
                            factor * std::sqrt(curvature + spring * spring));
                    }
                check(std::abs(molecularLogHarmonicRingPartition(
                                   positive, nodes, beta, .5) -
                               independent) < 1e-11,
                      "Finite-ring reactant partition must match an "
                      "independent Matsubara product");
            }
        bool refused = false;
        try {
            molecularLogTstVibrationalPartition(Vector::Ones(3), 2.);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused,
              "Positive minimum cannot substitute for an index-one TST "
              "reference");
        refused = false;
        Vector anisotropic = masses;
        anisotropic[0] = 2;
        try {
            molecularRigidModes(x, anisotropic);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused,
              "Molecular mass tensor must be isotropic within each atom");
        refused = false;
        std::vector<Vector> nodes(4, x);
        nodes.back() = Vector::Zero(5);
        try {
            molecularRingFluctuations(
                nodes, masses, std::vector<Matrix>(4, Matrix::Identity(9, 9)),
                2.);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused,
              "Every ring node must be checked before neighbour access");
        std::cout << checks
                  << " molecular rigid measure, independent inertia, quantum "
                     "partition and input checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
