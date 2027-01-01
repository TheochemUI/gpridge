// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The local rigid-motion copies and rgmin see the same geometries.
// The largest absolute difference is printed. A free geometry is
// compared with a bound from the Gram-Schmidt operation count.
//
// FrozenAtomDisagreementIsThePin and TiltedPeriodicAxisIsOneRotation record
// the inputs on which the two span different subspaces. They are the reason
// for the local bases: a test that fails because the library spans the same
// subspace allows its copy to go.

#include <gtest/gtest.h>
#include <rgmin.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "../../../gpr/auxiliary/LebedevLaikov.h"
#include "../../../gpr/dimer/Dimer.h"
#include "../../../gpr/ml/gp/RigidNullDeflation.h"

namespace {

struct LibraryCall {
    rgmin_rigid_workspace_t* workspace = rgmin_rigid_workspace_new();
    ~LibraryCall()
    {
        rgmin_rigid_workspace_free(workspace);
    }
    LibraryCall(const LibraryCall&) = delete;
    LibraryCall& operator=(const LibraryCall&) = delete;
    LibraryCall() = default;

    bool project(std::vector<double>& displacement, const double* position,
                 bool rotations, const double* masses, std::size_t n_mass,
                 const std::uint8_t* frozen, int broken_rx, int broken_ry,
                 int broken_rz)
    {
        if (workspace == nullptr) return false;
        const auto status = rgmin_rigid_project(
            workspace, displacement.data(), displacement.size(), position,
            masses, n_mass,
            rotations ? RGMIN_RIGID_TRANSLATION_ROTATION
                      : RGMIN_RIGID_TRANSLATION,
            0, 0, 0, 0, 0, frozen, 0, 0, 0, broken_rx, broken_ry, broken_rz);
        return status == RGMIN_SUCCESS;
    }
};

Eigen::VectorXd projectWith(const Eigen::MatrixXd& basis,
                            const Eigen::VectorXd& displacement)
{
    if (basis.cols() == 0) return displacement;
    return displacement - basis * (basis.transpose() * displacement);
}

// Independent generators: uniform translations and omega x (r - centroid).
// Two Gram-Schmidt passes. A generator whose norm is at most machine
// epsilon times the coordinate count times the radial extent is the
// vanished generator of a linear molecule.
Eigen::MatrixXd referenceBasis(const Eigen::VectorXd& position, bool rotations)
{
    const Eigen::Index n = position.size();
    const Eigen::Index n_atoms = n / 3;
    if (n_atoms <= 0 || n != 3 * n_atoms) return Eigen::MatrixXd(n, 0);
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (Eigen::Index atom = 0; atom < n_atoms; ++atom)
        centroid += position.segment<3>(3 * atom);
    centroid /= static_cast<double>(n_atoms);

    std::vector<Eigen::VectorXd> generators;
    generators.reserve(6);
    for (int axis = 0; axis < 3; ++axis) {
        Eigen::VectorXd translation = Eigen::VectorXd::Zero(n);
        for (Eigen::Index atom = 0; atom < n_atoms; ++atom)
            translation(3 * atom + axis) = 1.0;
        generators.push_back(translation);
    }
    if (rotations) {
        Eigen::VectorXd about_x = Eigen::VectorXd::Zero(n);
        Eigen::VectorXd about_y = Eigen::VectorXd::Zero(n);
        Eigen::VectorXd about_z = Eigen::VectorXd::Zero(n);
        for (Eigen::Index atom = 0; atom < n_atoms; ++atom) {
            const Eigen::Vector3d lever =
                position.segment<3>(3 * atom) - centroid;
            about_x(3 * atom + 1) = -lever(2);
            about_x(3 * atom + 2) = lever(1);
            about_y(3 * atom + 0) = lever(2);
            about_y(3 * atom + 2) = -lever(0);
            about_z(3 * atom + 0) = -lever(1);
            about_z(3 * atom + 1) = lever(0);
        }
        generators.push_back(about_x);
        generators.push_back(about_y);
        generators.push_back(about_z);
    }

    double extent = 0.0;
    for (Eigen::Index atom = 0; atom < n_atoms; ++atom)
        extent += (position.segment<3>(3 * atom) - centroid).squaredNorm();
    const double resolution = std::numeric_limits<double>::epsilon() *
                              static_cast<double>(n) *
                              std::max(std::sqrt(extent), 1.0);
    std::vector<Eigen::VectorXd> kept;
    for (const Eigen::VectorXd& generator: generators) {
        Eigen::VectorXd candidate = generator;
        for (int pass = 0; pass < 2; ++pass)
            for (const Eigen::VectorXd& axis: kept)
                candidate -= candidate.dot(axis) * axis;
        const double norm = candidate.norm();
        if (norm > resolution) kept.push_back(candidate / norm);
    }
    Eigen::MatrixXd basis(n, static_cast<Eigen::Index>(kept.size()));
    for (Eigen::Index column = 0; column < basis.cols(); ++column)
        basis.col(column) = kept[static_cast<std::size_t>(column)];
    return basis;
}

// Two passes, six generators, one dot product of length n per
// subtraction: 2 * 6 * 6 * n multiplications.
double gramSchmidtBound(Eigen::Index n, double scale)
{
    const double operations = 2.0 * 6.0 * 6.0 * static_cast<double>(n);
    return operations * std::numeric_limits<double>::epsilon() *
           std::max(scale, 1.0);
}

Eigen::VectorXd asVector(const std::vector<double>& values)
{
    return Eigen::Map<const Eigen::VectorXd>(
        values.data(), static_cast<Eigen::Index>(values.size()));
}

void fillBox(std::mt19937& rng, std::vector<double>& values)
{
    std::uniform_real_distribution<double> box(-1.0, 1.0);
    for (double& value: values)
        value = box(rng);
}

}  // namespace

TEST(RigidLibraryParity, FreeGeometriesMatchTheReferenceAndTheLibrary)
{
    std::mt19937 rng(1);
    LibraryCall library;
    double largest_copy = 0.0;
    double largest_reference = 0.0;
    int geometries = 0;
    int bands = 0;
    for (int sample = 0; sample < 220; ++sample) {
        const int n_atoms = 2 + (sample % 59);
        const bool linear = sample % 7 == 0;
        const bool coincident = sample % 11 == 0;
        const int images = 1 + (sample % 5);
        std::vector<double> position(static_cast<std::size_t>(3 * n_atoms));
        fillBox(rng, position);
        if (linear) {
            for (int atom = 0; atom < n_atoms; ++atom) {
                position[static_cast<std::size_t>(3 * atom)] =
                    static_cast<double>(atom);
                position[static_cast<std::size_t>(3 * atom + 1)] = 0.0;
                position[static_cast<std::size_t>(3 * atom + 2)] = 0.0;
            }
        }
        if (coincident && n_atoms >= 2 && !linear) {
            for (int axis = 0; axis < 3; ++axis)
                position[static_cast<std::size_t>(3 + axis)] = position[axis];
        }
        for (int image = 0; image < images; ++image) {
            std::vector<double> image_position = position;
            if (image > 0 && sample % 13 != 0) {
                for (double& value: image_position)
                    value += 0.01 * static_cast<double>(image);
            }
            std::vector<double> displacement(image_position.size());
            fillBox(rng, displacement);
            const Eigen::VectorXd position_v = asVector(image_position);
            const Eigen::VectorXd displacement_v = asVector(displacement);
            gpr::Coord coordinates(1, position_v.size());
            coordinates.row(0) = position_v.transpose();
            const Eigen::VectorXd copy_projected = projectWith(
                dimer::rigid_motion_basis(coordinates, true), displacement_v);
            const Eigen::VectorXd reference_projected =
                projectWith(referenceBasis(position_v, true), displacement_v);
            std::vector<double> library_displacement = displacement;
            ASSERT_TRUE(library.project(library_displacement,
                                        image_position.data(), true, nullptr, 0,
                                        nullptr, 0, 0, 0));
            const double scale =
                std::max(displacement_v.norm(), position_v.norm());
            const double bound = gramSchmidtBound(position_v.size(), scale);
            const double copy_diff =
                (copy_projected - asVector(library_displacement))
                    .cwiseAbs()
                    .maxCoeff();
            const double reference_diff =
                (reference_projected - asVector(library_displacement))
                    .cwiseAbs()
                    .maxCoeff();
            largest_copy = std::max(largest_copy, copy_diff);
            largest_reference = std::max(largest_reference, reference_diff);
            EXPECT_LE(copy_diff, bound);
            EXPECT_LE(reference_diff, bound);
            if (linear) {
                EXPECT_EQ(dimer::rigid_motion_basis(coordinates).cols(), 5);
                EXPECT_EQ(referenceBasis(position_v, true).cols(), 5);
                EXPECT_EQ(rgmin_rigid_workspace_rank(library.workspace), 5);
            }
            ++geometries;
            if (images > 1) ++bands;
        }
    }
    std::cout << "free geometries " << geometries << " bands " << bands
              << " largest copy difference " << largest_copy
              << " largest reference difference " << largest_reference << '\n';
    EXPECT_GE(geometries, 200);
    EXPECT_GT(bands, 0);
}

TEST(RigidLibraryParity, TranslationsOnlyMatch)
{
    std::mt19937 rng(2);
    LibraryCall library;
    double largest = 0.0;
    for (int sample = 0; sample < 40; ++sample) {
        const int n_atoms = 2 + sample;
        std::vector<double> position(static_cast<std::size_t>(3 * n_atoms));
        std::vector<double> displacement(position.size());
        fillBox(rng, position);
        fillBox(rng, displacement);
        const Eigen::VectorXd position_v = asVector(position);
        const Eigen::VectorXd displacement_v = asVector(displacement);
        gpr::Coord coordinates(1, position_v.size());
        coordinates.row(0) = position_v.transpose();
        const Eigen::VectorXd copy_projected = projectWith(
            dimer::rigid_motion_basis(coordinates, false), displacement_v);
        std::vector<double> library_displacement = displacement;
        ASSERT_TRUE(library.project(library_displacement, position.data(),
                                    false, nullptr, 0, nullptr, 0, 0, 0));
        const double difference =
            (copy_projected - asVector(library_displacement))
                .cwiseAbs()
                .maxCoeff();
        largest = std::max(largest, difference);
        EXPECT_LE(difference,
                  gramSchmidtBound(position_v.size(), displacement_v.norm()));
        EXPECT_EQ(rgmin_rigid_workspace_rank(library.workspace), 3);
    }
    std::cout << "translation largest difference " << largest << '\n';
}

TEST(RigidLibraryParity, UnequalMassesLeaveTheEuclideanProjector)
{
    std::mt19937 rng(3);
    LibraryCall library;
    double largest = 0.0;
    for (int sample = 0; sample < 30; ++sample) {
        const int n_atoms = 3 + sample;
        std::vector<double> position(static_cast<std::size_t>(3 * n_atoms));
        std::vector<double> displacement(position.size());
        std::vector<double> masses(static_cast<std::size_t>(n_atoms));
        fillBox(rng, position);
        fillBox(rng, displacement);
        std::uniform_real_distribution<double> mass_box(0.5, 20.0);
        for (double& mass: masses)
            mass = mass_box(rng);
        std::vector<double> weighted = displacement;
        std::vector<double> plain = displacement;
        ASSERT_TRUE(library.project(plain, position.data(), true, nullptr, 0,
                                    nullptr, 0, 0, 0));
        ASSERT_TRUE(library.project(weighted, position.data(), true,
                                    masses.data(), masses.size(), nullptr, 0, 0,
                                    0));
        const double difference =
            (asVector(plain) - asVector(weighted)).cwiseAbs().maxCoeff();
        largest = std::max(largest, difference);
        EXPECT_LE(difference,
                  gramSchmidtBound(static_cast<Eigen::Index>(position.size()),
                                   asVector(displacement).norm()));
    }
    std::cout << "unequal mass largest difference " << largest << '\n';
}

TEST(RigidLibraryParity, FrozenAtomDisagreementIsThePin)
{
    const double position[] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                               0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    Eigen::VectorXd displacement(12);
    displacement << 0.2, -0.1, 0.3, 0.4, 0.0, 1.0, -0.2, 0.5, 0.0, 0.1, -1.0,
        0.2;
    gpr::Coord coordinates(1, 12);
    for (int i = 0; i < 12; ++i)
        coordinates(0, i) = position[i];
    const Eigen::VectorXd copy_projected =
        projectWith(dimer::rigid_motion_basis(coordinates), displacement);
    std::uint8_t frozen[12] = {1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<double> library_displacement(displacement.data(),
                                             displacement.data() + 12);
    LibraryCall library;
    ASSERT_TRUE(library.project(library_displacement, position, true, nullptr,
                                0, frozen, 0, 0, 0));
    const double difference =
        (copy_projected - asVector(library_displacement)).cwiseAbs().maxCoeff();
    std::cout << "frozen largest difference " << difference << '\n';
    EXPECT_GT(difference, 1.0e-8);
    EXPECT_EQ(rgmin_rigid_workspace_rank(library.workspace), 3);
    for (int axis = 0; axis < 3; ++axis)
        EXPECT_DOUBLE_EQ(library_displacement[static_cast<std::size_t>(axis)],
                         displacement(axis));
}

TEST(RigidLibraryParity, NearlyLinearRotationIsARealSymmetry)
{
    // Bend of 1e-12 rad. Both the reference and rgmin resolve the axial
    // rotation above coordinate roundoff and return rank 6.
    const double bend = 1.0e-12;
    Eigen::VectorXd position(9);
    position << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, bend, 0.0;
    const Eigen::MatrixXd reference = referenceBasis(position, true);
    ASSERT_EQ(reference.cols(), 6);
    Eigen::VectorXd axial = Eigen::VectorXd::Zero(9);
    Eigen::Vector3d centroid(1.0, bend / 3.0, 0.0);
    for (int atom = 0; atom < 3; ++atom) {
        const Eigen::Vector3d lever = position.segment<3>(3 * atom) - centroid;
        const Eigen::Vector3d spin = Eigen::Vector3d::UnitX().cross(lever);
        axial.segment<3>(3 * atom) = spin;
    }
    const double removed =
        (projectWith(reference, axial)).norm() / axial.norm();
    EXPECT_LT(removed, gramSchmidtBound(9, 1.0));

    std::vector<double> library_displacement(axial.data(), axial.data() + 9);
    LibraryCall library;
    ASSERT_TRUE(library.project(library_displacement, position.data(), true,
                                nullptr, 0, nullptr, 0, 0, 0));
    const double library_removed =
        asVector(library_displacement).norm() / axial.norm();
    std::cout << "nearly linear reference residual " << removed
              << " library residual " << library_removed << " library rank "
              << rgmin_rigid_workspace_rank(library.workspace) << '\n';
    EXPECT_LT(library_removed, gramSchmidtBound(9, 1.0));
    EXPECT_EQ(rgmin_rigid_workspace_rank(library.workspace), 6);

    // Pair energy 1/r is invariant under rotation, so its gradient is
    // orthogonal to the axial generator.
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(9);
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            const Eigen::Vector3d delta =
                position.segment<3>(3 * j) - position.segment<3>(3 * i);
            const double r = delta.norm();
            const Eigen::Vector3d force = delta / (r * r * r);
            gradient.segment<3>(3 * i) += force;
            gradient.segment<3>(3 * j) -= force;
        }
    }
    const double coupling =
        std::abs(gradient.dot(axial)) / (gradient.norm() * axial.norm());
    std::cout << "nearly linear gradient coupling " << coupling << '\n';
    EXPECT_LT(coupling, gramSchmidtBound(9, 1.0));
}

TEST(RigidLibraryParity, TiltedPeriodicAxisIsOneRotation)
{
    Eigen::RowVectorXd coords(9);
    coords << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0;
    const double cell[9] = {10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    gpr::EigenMatrix rigid;
    gpr::EigenMatrix complement;
    ASSERT_TRUE(gpr::detail::buildRigidMotionBasisForGeometry(
        coords, cell, rigid, complement));
    EXPECT_EQ(rigid.cols(), 4);
    Eigen::Vector3d axis(1.0, 1.0, 0.0);
    axis.normalize();
    const Eigen::Vector3d centroid(1.0 / 3.0, 1.0 / 3.0, 0.0);
    const Eigen::VectorXd positions = coords.transpose();
    Eigen::VectorXd spin = Eigen::VectorXd::Zero(9);
    for (int atom = 0; atom < 3; ++atom)
        spin.segment<3>(3 * atom) =
            axis.cross(positions.segment<3>(3 * atom) - centroid);
    const double residual =
        (spin - rigid * (rigid.transpose() * spin)).norm() / spin.norm();
    std::vector<double> about_z(spin.data(), spin.data() + spin.size());
    LibraryCall library;
    ASSERT_TRUE(library.project(about_z, positions.data(), true, nullptr, 0,
                                nullptr, 1, 1, 0));
    const double coordinate_residual = asVector(about_z).norm() / spin.norm();
    std::cout << "tilted axis local residual " << residual
              << " z-rotation residual " << coordinate_residual
              << " local columns " << rigid.cols() << '\n';
    EXPECT_LT(residual, gramSchmidtBound(9, spin.norm()));
    EXPECT_GT(coordinate_residual, 0.5);
}

TEST(RigidLibraryParity, KabschOrientationMatchesTheLibrary)
{
    std::mt19937 rng(4);
    double largest = 0.0;
    int compared = 0;
    for (int sample = 0; sample < 200; ++sample) {
        const int n_atoms = 2 + (sample % 59);
        const bool linear = sample % 5 == 0;
        const bool identical = sample % 17 == 0;
        std::vector<double> reference(static_cast<std::size_t>(3 * n_atoms));
        std::vector<double> mobile(reference.size());
        fillBox(rng, reference);
        fillBox(rng, mobile);
        if (linear) {
            for (int atom = 0; atom < n_atoms; ++atom) {
                reference[static_cast<std::size_t>(3 * atom + 1)] = 0.0;
                reference[static_cast<std::size_t>(3 * atom + 2)] = 0.0;
                mobile[static_cast<std::size_t>(3 * atom + 1)] = 0.0;
                mobile[static_cast<std::size_t>(3 * atom + 2)] = 0.0;
            }
        }
        if (identical) mobile = reference;
        std::vector<double> aligned = mobile;
        double rmsd = 0.0;
        ASSERT_EQ(
            rgmin_rigid_align(aligned.data(), reference.data(),
                              reference.size(), nullptr, 0, 0, 0, 0, &rmsd),
            RGMIN_SUCCESS);
        const auto copy = aux::detail::kabschOrientation(asVector(reference),
                                                         asVector(mobile));
        const Eigen::VectorXd library_aligned = asVector(aligned);
        const double difference =
            (copy.positions - library_aligned).cwiseAbs().maxCoeff();
        const double scale =
            std::max(asVector(reference).norm(), asVector(mobile).norm());
        if (copy.passthrough) {
            const double drift =
                (asVector(mobile) - library_aligned).cwiseAbs().maxCoeff();
            largest = std::max(largest, drift);
            EXPECT_LT(drift, 1.0e-9);
        } else {
            largest = std::max(largest, difference);
            EXPECT_LE(difference,
                      gramSchmidtBound(copy.positions.size(), scale));
            Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> prod(
                mobile.data(), 3, n_atoms);
            // x_eval = rotation * x_caller + translation.
            const Eigen::Matrix<double, 3, Eigen::Dynamic> rebuilt =
                (copy.rotation * prod).colwise() + copy.translation;
            Eigen::Map<const Eigen::VectorXd> rebuilt_flat(
                rebuilt.data(), copy.positions.size());
            const double rotation_gap =
                (rebuilt_flat - copy.positions).cwiseAbs().maxCoeff();
            largest = std::max(largest, rotation_gap);
            EXPECT_LE(rotation_gap,
                      gramSchmidtBound(copy.positions.size(), scale));
        }
        ++compared;
    }
    std::cout << "kabsch orientations " << compared << " largest difference "
              << largest << '\n';
    EXPECT_GE(compared, 200);
}

TEST(RigidLibraryParity, OracleForcesUseTheInverseOfTheMeasuredFrame)
{
    // A quarter turn about z followed by translation (3, 4, 5).
    Eigen::VectorXd mobile(12), target(12);
    mobile << 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3;
    target << 3, 4, 5, 3, 5, 5, 1, 4, 5, 3, 4, 8;
    const auto frame = aux::detail::kabschOrientation(target, mobile);
    ASSERT_FALSE(frame.passthrough);
    EXPECT_TRUE(frame.positions.isApprox(target, 1e-14));
    EXPECT_TRUE(frame.translation.isApprox(Eigen::Vector3d(3, 4, 5), 1e-14));
    Eigen::Vector3d force(2, 3, 4);
    aux::pullForcesToCallerFrame(force.data(), 1, frame.rotation);
    EXPECT_TRUE(force.isApprox(Eigen::Vector3d(3, -2, 4), 1e-14));

    const auto same = aux::detail::kabschOrientation(mobile, mobile);
    EXPECT_TRUE(same.passthrough);
    EXPECT_EQ(same.positions, mobile);
}
