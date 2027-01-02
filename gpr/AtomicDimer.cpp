// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * AtomicDimer.cpp
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "AtomicDimer.h"

#ifndef USE_READCON_DB
namespace readcon_db {
class Corpus { };
}  // namespace readcon_db
#endif

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>

#include "linalg/CanonicalEigen.h"
#include "linalg/SafeMath.h"
#include "neb/OracleStencil.h"
#include "neb/RgsaddleSurface.h"
#include "neb/VibrationalIndexGate.h"
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_HAVE_MPI)
#include <mpi.h>
#endif
#include <unistd.h>

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <ostream>
#include <sstream>
#include <vector>

#include "../managers/io/FileManager.h"
#include "auxiliary/Distance.h"
#include "auxiliary/ElementPairContactFloor.h"
#include "auxiliary/ForceNorm.h"
#include "auxiliary/InternalCoordinates.h"
#include "auxiliary/MinImage.h"
#include "auxiliary/MlflowFileStore.h"
#include "auxiliary/PairDistanceDomain.h"
#include "auxiliary/ReactiveAtomTypes.h"
#include "dimer/Dimer.h"
#include "gpr/Enums.h"
#include "linalg/RayleighRitz.h"
#include "managers/io/ReadConLoader.h"
#include "managers/io/ReadconAbi.h"
#include "ml/GaussianProcessRegression.h"
#include "ml/ObservationAcquisition.h"
#include "ml/PhaseTimers.h"
#include "ml/TrustRadius.h"
#include "optimization/CartesianMasses.h"
#include "optimization/ConsistentForceModel.h"
#include "optimization/MeasuredCubicStencil.h"
#include "optimization/MeasuredCurvatureMetric.h"
#include "optimization/MeasuredCurvatureSpectrum.h"
#include "optimization/PhysicalCurvatureBasis.h"
#include "optimization/QuadraticFrame.h"
#include "optimization/RestrictedPartitionedRfo.h"
#include "optimization/RichardsonCurvature.h"
#include "optimization/SecantHessian.h"
#include "optimization/SmoothedCurvatureSpectrum.h"
#include "optimization/SpectralResidualStep.h"
#include "optimization/SpectralTrustRegion.h"
#include "optimization/StationaryCurvature.h"
#include "optimization/StencilIndex.h"
#include "potentials/OracleBatch.h"
#include "potentials/PotentialWrapper.h"
#include "readcon-core.h"
#include "structures/Structures.h"
#ifdef USE_READCON_DB
#include <rgpot/elements.hpp>

#include "managers/io/ReadconDbAbi.h"
#include "readcon-db.h"
#endif

#ifdef WITH_HDF5

#define H5_USE_EIGEN
#include "../managers/io/H5Dump.h"

#ifdef H5_USE_EIGEN
#include <Eigen/Eigen>
#endif

#endif

namespace atmd {

namespace {

double finiteAbsOrInf(const double value)
{
    if (!std::isfinite(value)) return std::numeric_limits<double>::infinity();
    return std::abs(value);
}

// Joint posterior covariances are reported in physical output units.
// LikGaussian keeps the likelihood variance in standardized training
// units: the physical variance divided by the squared output scale.
// IMSPE adds that variance to the candidate covariance and compares the
// reduction to it, so both have to be the physical value.
double physicalLikelihoodNoiseVariance(
    const gpr::GaussianProcessRegression& model)
{
    const double training = model.getLikGaussian().getSigma2();
    if (!std::isfinite(training) || training < 0.0)
        return std::numeric_limits<double>::infinity();
    const double scale = model.outputScale();
    double scale_squared = 1.0;
    if (std::isfinite(scale) && scale > 0.0) {
        const double squared = scale * scale;
        if (std::isfinite(squared) && squared > 0.0) scale_squared = squared;
    }
    return training * scale_squared;
}

double maxPredictiveForceVariance(const gpr::Coord& gradient_variance,
                                  const ConvergenceNormType norm_type)
{
    if (gradient_variance.size() == 0)
        return std::numeric_limits<double>::infinity();

    double max_variance = 0.0;
    switch (norm_type) {
        case ConvergenceNormType::LINF_NORM:
            for (Eigen::Index i = 0; i < gradient_variance.size(); ++i) {
                max_variance =
                    std::max(max_variance,
                             finiteAbsOrInf(*(gradient_variance.data() + i)));
            }
            return max_variance;
        case ConvergenceNormType::MAX_FORCE_ON_ATOM: {
            if (gradient_variance.cols() % 3 != 0)
                return std::numeric_limits<double>::infinity();
            const Eigen::Index num_atoms = gradient_variance.cols() / 3;
            for (Eigen::Index row = 0; row < gradient_variance.rows(); ++row) {
                for (Eigen::Index atom = 0; atom < num_atoms; ++atom) {
                    double atom_trace = 0.0;
                    for (Eigen::Index axis = 0; axis < 3; ++axis) {
                        atom_trace += finiteAbsOrInf(
                            gradient_variance(row, 3 * atom + axis));
                    }
                    max_variance = std::max(max_variance, atom_trace);
                }
            }
            return max_variance;
        }
        case ConvergenceNormType::L2_NORM:
        default:
            for (Eigen::Index row = 0; row < gradient_variance.rows(); ++row) {
                double trace = 0.0;
                for (Eigen::Index col = 0; col < gradient_variance.cols();
                     ++col) {
                    trace += finiteAbsOrInf(gradient_variance(row, col));
                }
                max_variance = std::max(max_variance, trace);
            }
            return max_variance;
    }
}

bool mpiWorld(int& rank, int& nprocs)
{
    rank = 0;
    nprocs = 1;
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_HAVE_MPI)
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (!mpi_up) return false;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    return nprocs > 1;
#else
    return false;
#endif
}

template <typename Matrix>
void broadcastDenseMatrix(Matrix& matrix, int root_rank = 0)
{
    int rank = 0;
    int nprocs = 1;
    if (!mpiWorld(rank, nprocs)) return;

#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_HAVE_MPI)
    int shape[2] = {0, 0};
    if (rank == root_rank) {
        shape[0] = static_cast<int>(matrix.rows());
        shape[1] = static_cast<int>(matrix.cols());
    }
    MPI_Bcast(shape, 2, MPI_INT, root_rank, MPI_COMM_WORLD);
    if (rank != root_rank) {
        matrix.resize(shape[0], shape[1]);
    }
    const int count = shape[0] * shape[1];
    if (count > 0) {
        MPI_Bcast(matrix.data(), count, MPI_DOUBLE, root_rank, MPI_COMM_WORLD);
    }
#endif
}

void broadcastObservation(gpr::Observation& obs, int root_rank = 0)
{
    broadcastDenseMatrix(obs.R, root_rank);
    broadcastDenseMatrix(obs.E, root_rank);
    broadcastDenseMatrix(obs.G, root_rank);
}

bool broadcastBool(bool value, int root_rank = 0)
{
    int rank = 0;
    int nprocs = 1;
    if (!mpiWorld(rank, nprocs)) return value;

#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_HAVE_MPI)
    int flag = value ? 1 : 0;
    MPI_Bcast(&flag, 1, MPI_INT, root_rank, MPI_COMM_WORLD);
    return flag != 0;
#else
    return value;
#endif
}

double broadcastDouble(double value, int root_rank = 0)
{
    int rank = 0;
    int nprocs = 1;
    if (!mpiWorld(rank, nprocs)) return value;

#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_HAVE_MPI)
    MPI_Bcast(&value, 1, MPI_DOUBLE, root_rank, MPI_COMM_WORLD);
#endif
    return value;
}

void broadcastIndex(gpr::Index_t& value, int root_rank = 0)
{
    int rank = 0;
    int nprocs = 1;
    if (!mpiWorld(rank, nprocs)) return;

#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_HAVE_MPI)
    long long wire = static_cast<long long>(value);
    MPI_Bcast(&wire, 1, MPI_LONG_LONG, root_rank, MPI_COMM_WORLD);
    value = static_cast<gpr::Index_t>(wire);
#endif
}

Eigen::MatrixXd projectedCartesianBasis(const gpr::Coord& R, Eigen::Index dof,
                                        const gpr::AtomsConfiguration& config)
{
    std::vector<Eigen::VectorXd> basis;
    basis.reserve(static_cast<std::size_t>(dof));
    const double threshold =
        std::sqrt(std::numeric_limits<double>::epsilon()) *
        std::sqrt(static_cast<double>(std::max<Eigen::Index>(dof, 1)));

    Eigen::MatrixXd excluded(dof, 0);
    const bool anchored = config.atoms_froz_active.positions.size() > 0 ||
                          config.atoms_froz_inactive.positions.size() > 0;
    if (!anchored && R.size() > 0 && R.rows() == 1 && R.cols() == dof &&
        dof % 3 == 0)
        excluded = dimer::rigid_motion_basis(
            R, !gpr::geometry::cellIsMicLattice(config.cell));
    for (Eigen::Index c = 0; c < dof; ++c) {
        Eigen::VectorXd v = Eigen::VectorXd::Zero(dof);
        v(c) = 1.0;
        v -= excluded * (excluded.transpose() * v);
        for (const Eigen::VectorXd& q: basis)
            v -= q.dot(v) * q;
        const double norm = v.norm();
        if (norm > threshold) basis.push_back(v / norm);
    }

    Eigen::MatrixXd Q(dof, static_cast<Eigen::Index>(basis.size()));
    for (Eigen::Index c = 0; c < Q.cols(); ++c)
        Q.col(c) = basis[static_cast<std::size_t>(c)];
    return Q;
}

bool directionsSpanTwoNegativeCurvatures(
    const gpr::GaussianProcessRegression::MeanHessianAction& hessian,
    const gpr::Coord& positions, const Eigen::VectorXd& first,
    const Eigen::VectorXd& second, const gpr::AtomsConfiguration& config)
{
    if (first.size() != positions.cols() || second.size() != first.size() ||
        !first.allFinite() || !second.allFinite())
        return false;
    const Eigen::MatrixXd physical =
        projectedCartesianBasis(positions, first.size(), config);
    if (physical.cols() < 2) return false;
    Eigen::VectorXd axis = physical * (physical.transpose() * first);
    const double axis_norm = axis.norm();
    if (!(axis_norm > 0.0) || !std::isfinite(axis_norm)) return false;
    axis /= axis_norm;
    Eigen::VectorXd transverse = physical * (physical.transpose() * second);
    transverse -= axis * axis.dot(transverse);
    const double transverse_norm = transverse.norm();
    const double eps = std::numeric_limits<double>::epsilon();
    if (!std::isfinite(transverse_norm) ||
        transverse_norm <= std::sqrt(eps) * second.norm())
        return false;
    transverse /= transverse_norm;
    Eigen::VectorXd axis_action, transverse_action;
    if (!hessian(axis, axis_action) ||
        !hessian(transverse, transverse_action) ||
        axis_action.size() != first.size() ||
        transverse_action.size() != first.size() || !axis_action.allFinite() ||
        !transverse_action.allFinite())
        return false;
    Eigen::Matrix2d projected;
    projected(0, 0) = axis.dot(axis_action);
    projected(1, 1) = transverse.dot(transverse_action);
    projected(0, 1) = projected(1, 0) =
        0.5 * (axis.dot(transverse_action) + transverse.dot(axis_action));
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> spectrum(projected);
    // The negative subspace must resolve the Cartesian dot-product and
    // projection roundoff. Two negative Ritz values imply at least two
    // unstable directions without assembling the complete Hessian.
    const double roundoff =
        8.0 * eps * static_cast<double>(first.size()) *
        std::max(axis_action.norm(), transverse_action.norm());
    return spectrum.info() == Eigen::Success &&
           spectrum.eigenvalues()(1) < -roundoff;
}

gpr::Coord rowModeFromVector(const Eigen::VectorXd& mode)
{
    if (mode.size() == 0 || mode.norm() == 0.0) return {};
    Eigen::VectorXd normalized = mode / mode.norm();
    Eigen::Index pivot = 0;
    normalized.cwiseAbs().maxCoeff(&pivot);
    if (normalized(pivot) < 0.0) normalized *= -1.0;
    gpr::Coord out(1, normalized.size());
    out.row(0) = normalized.transpose();
    return out;
}

}  // namespace

bool shouldLogDimerFinalState(const gpr::Index_t debug_level) noexcept
{
    return debug_level == DEBUG_L1 || debug_level == DEBUG_L2 ||
           debug_level == DEBUG_L3;
}

void writeDimerCampaignSummary(std::ostream& os, double energy, bool converged,
                               double energy_zero)
{
    os << "Saddle energy (eV): " << energy << "\n";
    os << "Saddle energy zero-level (eV): " << energy_zero << "\n";
    os << "Converged: " << (converged ? "yes" : "no") << "\n";
}

Eigen::Index selectHssvdModeIndex(const Eigen::VectorXd& eigenvalues,
                                  const Eigen::MatrixXd& eigenvectors,
                                  const Eigen::VectorXd& reference,
                                  HssvdModeSelectionPolicy policy) noexcept
{
    if (eigenvalues.size() == 0) return 0;

    Eigen::Index lowest_index = 0;
    eigenvalues.minCoeff(&lowest_index);
    double scale = 0.0;
    for (Eigen::Index i = 0; i < eigenvalues.size(); ++i) {
        if (std::isfinite(eigenvalues(i)))
            scale = std::max(scale, std::abs(eigenvalues(i)));
    }
    if (policy == HssvdModeSelectionPolicy::LowestCurvature ||
        eigenvectors.cols() != eigenvalues.size() ||
        eigenvectors.rows() != reference.size() || !reference.allFinite() ||
        reference.norm() == 0.0) {
        return lowest_index;
    }

    // A dot product inside the square root of epsilon is the eigensolver's
    // residual, not a connection. OpenBLAS, the reference LAPACK and Eigen
    // leave different residuals, so the larger of two 1e-13 overlaps is not
    // a direction. Treating it as one makes a saddle search take a different
    // mode, and a different number of oracle calls, after a basis change.
    const double resolved_overlap =
        std::sqrt(std::numeric_limits<double>::epsilon()) * reference.norm();
    Eigen::Index selected_index = -1;
    double selected_overlap = -1.0;
    for (Eigen::Index i = 0; i < eigenvalues.size(); ++i) {
        // A curvature inside the eigensolver's backward error is not a
        // negative mode. OpenBLAS and the reference LAPACK flip that sign.
        if (!gpr::linalg::curvatureIsNegative(eigenvalues(i), scale,
                                              eigenvalues.size()) ||
            !eigenvectors.col(i).allFinite()) {
            continue;
        }
        const double overlap = std::abs(eigenvectors.col(i).dot(reference));
        if (!(overlap > resolved_overlap)) continue;
        if (selected_index < 0 || overlap > selected_overlap ||
            (overlap == selected_overlap &&
             eigenvalues(i) < eigenvalues(selected_index))) {
            selected_index = i;
            selected_overlap = overlap;
        }
    }
    if (selected_index >= 0) return selected_index;
    // The reference does not meet any negative mode above the eigensolver
    // residual. Fall back to the lowest-curvature mode (already canonically
    // tie-broken by canonicalizeEigenpairs when degenerate) rather than
    // comparing eigenvectors lexicographically across distinct eigenvalues,
    // where ~1e-13 symmetry-zero noise flips the choice across BLAS/LAPACK
    // backends.
    return lowest_index;
}

const gpr::Coord& selectHssvdModeReference(
    const gpr::Coord& initial_reference, const gpr::Coord& current_orientation,
    HssvdModeSelectionPolicy policy, bool preserve_initial_reference) noexcept
{
    if (policy == HssvdModeSelectionPolicy::ReferenceConnectedNegative &&
        preserve_initial_reference) {
        return initial_reference;
    }
    return current_orientation;
}

#ifdef USE_READCON_DB
namespace {
const char* dimerTraceElementSymbol(int atomic_number)
{
    constexpr int last_trace_element = 103;
    if (atomic_number < 1 || atomic_number > last_trace_element) return "X";
    return rgpot::elements::symbols[static_cast<std::size_t>(atomic_number - 1)]
        .data();
}

uint64_t dimerTraceTrajId(const std::string& phase)
{
    if (phase.find("initial_rotations") != std::string::npos) return 3;
    if (phase.find("inner_loop") != std::string::npos) return 2;
    if (phase.find("outer_loop") != std::string::npos) return 1;
    return 0;
}

// Moving atoms in file order when the observation is that set.
// callGeneralPotentialFromEON passes one species per coordinate atom,
// gathered the same way: a loaded configuration stores frozen atoms
// first, so the full atomicNrs row is not the species of the packed
// coordinates. An empty result means the configuration is already in
// coordinate order.
std::vector<Eigen::Index> dimerTraceMovingAtoms(
    const gpr::AtomsConfiguration& cfg, Eigen::Index natoms)
{
    const Eigen::Index species_n = cfg.atomicNrs.size();
    if (!(species_n > natoms) || cfg.is_frozen.size() != species_n) return {};
    std::vector<Eigen::Index> moving;
    moving.reserve(static_cast<std::size_t>(natoms));
    for (Eigen::Index atom = 0; atom < species_n; ++atom) {
        if (cfg.is_frozen(0, atom) != MOVING_ATOM) continue;
        moving.push_back(atom);
    }
    if (static_cast<Eigen::Index>(moving.size()) != natoms) return {};
    return moving;
}

// .con stores edge lengths and crystallographic angles (alpha, beta,
// gamma, degrees), not the entries of the lattice matrix. An
// axis-aligned box is already that record: the diagonal entries are
// the lengths, and a non-positive or non-finite edge is the 25 Å
// stand-in. Any other box is the cell passed to the oracle, so the
// lengths are the lattice-vector norms and the angles are the angles
// between them.
void dimerTraceConCell(const gpr::vector3_reg (&lattice)[3], double cell[3],
                       double angles[3])
{
    const double box[9] = {lattice[0](0), lattice[0](1), lattice[0](2),
                           lattice[1](0), lattice[1](1), lattice[1](2),
                           lattice[2](0), lattice[2](1), lattice[2](2)};
    const bool axis_aligned = box[1] == 0.0 && box[2] == 0.0 && box[3] == 0.0 &&
                              box[5] == 0.0 && box[6] == 0.0 && box[7] == 0.0;
    if (axis_aligned) {
        cell[0] = box[0];
        cell[1] = box[4];
        cell[2] = box[8];
        if (!(std::isfinite(cell[0]) && cell[0] > 0.0)) cell[0] = 25.0;
        if (!(std::isfinite(cell[1]) && cell[1] > 0.0)) cell[1] = 25.0;
        if (!(std::isfinite(cell[2]) && cell[2] > 0.0)) cell[2] = 25.0;
        angles[0] = 90.0;
        angles[1] = 90.0;
        angles[2] = 90.0;
        return;
    }

    double unit[3][3] = {};
    bool valid[3] = {false, false, false};
    for (int axis = 0; axis < 3; ++axis) {
        const double x = box[3 * axis];
        const double y = box[3 * axis + 1];
        const double z = box[3 * axis + 2];
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
            const double norm = gpr::safemath::blueNorm2(box + 3 * axis, 3);
            if (std::isfinite(norm) && norm > 0.0) {
                const double ux = x / norm;
                const double uy = y / norm;
                const double uz = z / norm;
                if (std::isfinite(ux) && std::isfinite(uy) &&
                    std::isfinite(uz)) {
                    cell[axis] = norm;
                    unit[axis][0] = ux;
                    unit[axis][1] = uy;
                    unit[axis][2] = uz;
                    valid[axis] = true;
                    continue;
                }
            }
        }
        cell[axis] = 25.0;
    }

    // Use Kahan Sec. 12 angle on unit vectors so near-collinear, antiparallel,
    // and extreme-scale cells retain full 53-bit precision.
    const auto degrees = [](const double u[3], const double v[3]) {
        const double angle =
            gpr::safemath::kahanAngle(u, v, 3) * (180.0 / std::numbers::pi);
        return std::isfinite(angle) ? angle : 90.0;
    };
    // alpha is the angle between b and c, beta between a and c, gamma
    // between a and b. That is the .con order.
    angles[0] = (valid[1] && valid[2]) ? degrees(unit[1], unit[2]) : 90.0;
    angles[1] = (valid[0] && valid[2]) ? degrees(unit[0], unit[2]) : 90.0;
    angles[2] = (valid[0] && valid[1]) ? degrees(unit[0], unit[1]) : 90.0;
}

// Returns an owned RKRConFrame*; the caller frees it with
// free_rkr_frame. Previously this serialised the frame to a temporary
// file and read it back as text, which cost a filesystem round trip per
// observation before the ingest did a second one.
readcon::RKRConFrame* buildDimerTraceFrame(
    const gpr::Observation& obs, const std::string& phase, size_t idx,
    const gpr::AtomsConfiguration& atoms_config,
    const gpr::vector3_reg (&cell_dimensions)[3])
{
    if (obs.R.rows() < 1 || obs.R.cols() < 3) return nullptr;
    const Eigen::Index natoms = obs.R.cols() / 3;
    if (natoms <= 0) return nullptr;

    double cell[3];
    double angles[3];
    dimerTraceConCell(cell_dimensions, cell, angles);
    const double energy =
        (obs.E.rows() > 0 && obs.E.cols() > 0) ? obs.E(0, 0) : 0.0;
    char meta[256];
    std::snprintf(
        meta, sizeof meta,
        "{\"energy\": %.17g, \"frame_index\": %zu, \"phase\": \"%s\"}", energy,
        idx, phase.c_str());

    ::gpr::readcon_abi::requireCompatibleLibrary();
    readcon::RKRConFrameBuilder* builder =
        readcon::rkr_frame_new(cell, angles, "Generated by gprd", meta, "", "");
    if (!builder) return nullptr;
    // wrap d6e2084 ignores prebox1; metadata is set on the builder.
    (void)readcon::rkr_frame_builder_set_metadata_json(builder, meta);
    (void)readcon::rkr_frame_builder_set_energy(builder, energy);
    (void)readcon::rkr_frame_builder_set_frame_index(
        builder, static_cast<uint64_t>(idx));
    (void)readcon::rkr_frame_builder_set_string_metadata(builder, "role",
                                                         phase.c_str());
    const bool have_forces = obs.G.rows() > 0 && obs.G.cols() >= 3 * natoms &&
                             obs.G.row(0).allFinite();
    if (have_forces) {
        std::vector<double> flat(static_cast<std::size_t>(3 * natoms));
        for (Eigen::Index k = 0; k < 3 * natoms; ++k)
            flat[static_cast<std::size_t>(k)] = obs.G(0, k);
        const double fmax = gpr::io::maxAtomicForce(
            flat.data(), static_cast<std::size_t>(natoms));
        if (std::isfinite(fmax))
            (void)readcon::rkr_frame_builder_set_scalar_metadata(builder,
                                                                 "fmax", fmax);
    }

    const std::vector<Eigen::Index> moving =
        dimerTraceMovingAtoms(atoms_config, natoms);
    bool ok = true;
    for (Eigen::Index a = 0; a < natoms && ok; ++a) {
        const Eigen::Index src =
            moving.empty() ? a : moving[static_cast<std::size_t>(a)];
        int z = 1;
        if (atoms_config.atomicNrs.size() > src) {
            z = static_cast<int>(atoms_config.atomicNrs(0, src));
        }
        bool frozen = false;
        if (atoms_config.is_frozen.size() > src) {
            frozen = atoms_config.is_frozen(0, src) != MOVING_ATOM;
        }
        uint64_t atom_id = static_cast<uint64_t>(a);
        const bool id_follows_file =
            moving.empty() ||
            atoms_config.id.size() == atoms_config.atomicNrs.size();
        if (id_follows_file && atoms_config.id.size() > src) {
            atom_id = static_cast<uint64_t>(atoms_config.id(0, src));
        } else if (atoms_config.id.size() > a) {
            atom_id = static_cast<uint64_t>(atoms_config.id(0, a));
        }
        double force_buf[3];
        const double* force = nullptr;
        if (have_forces) {
            // obs.G is the energy gradient; the CON section holds forces.
            force_buf[0] = -obs.G(0, 3 * a);
            force_buf[1] = -obs.G(0, 3 * a + 1);
            force_buf[2] = -obs.G(0, 3 * a + 2);
            force = force_buf;
        }
        if (gpr::io::addAtomWithOptionalForce(
                builder, dimerTraceElementSymbol(z), obs.R(0, 3 * a),
                obs.R(0, 3 * a + 1), obs.R(0, 3 * a + 2), frozen, atom_id, 1.0,
                force) != 0) {
            ok = false;
        }
    }
    if (!ok) {
        readcon::free_rkr_frame_builder(builder);
        return nullptr;
    }
    readcon::RKRConFrame* frame = readcon::rkr_frame_builder_build(&builder);
    if (!frame) return nullptr;

    return frame;
}
}  // namespace
#endif

DimerOracleProgressAction selectDimerOracleProgressAction(
    bool path_leashed_recovery, bool oracle_certified, double best_oracle_force,
    double trial_oracle_force) noexcept
{
    if (!path_leashed_recovery || !oracle_certified ||
        !std::isfinite(best_oracle_force)) {
        return DimerOracleProgressAction::ContinueBurst;
    }
    return std::isfinite(trial_oracle_force) &&
                   trial_oracle_force < best_oracle_force
               ? DimerOracleProgressAction::ContinueBurst
               : DimerOracleProgressAction::RestoreBestAndHandBack;
}

bool is_subsystem(const gpr::AtomsConfiguration& atoms_config)
{
    return atoms_config.atoms_froz_active.positions.size() > 0 ||
           atoms_config.atoms_froz_inactive.positions.size() > 0;
}

AtomicDimer::AtomicDimer()
{
    clear();

    // Planted CuH2 fixture cell: orthorhombic 15.35 x 21.70 x 100.
    cell_dimensions[0] = {15.3455999999999992, 0., 0.};
    cell_dimensions[1] = {0., 21.7020000000000017, 0.};
    cell_dimensions[2] = {0., 0., 100.0000000000000000};

    // Self-owned path. ~attachExternalGP~ repoints ~gpr_model~ at a
    // caller-owned GP and releases this allocation. Eager allocation
    // keeps default construction usable without a separate attach step.
    owned_gpr_model_ = std::make_unique<gpr::GaussianProcessRegression>();
    gpr_model = owned_gpr_model_.get();
    uses_external_gp_ = false;
    preserve_seed_kernel_ = false;

    num_of_gen_potential_calls = 0;
    profile_phase_timing_ = false;
    early_params._threshold = 0.4;
    early_params._use_adaptive_threshold = false;
    early_params._adaptive_A = 1.3;
    early_params._adaptive_floor = 0.25;
    early_params._adaptive_t_min = 0.15;
    early_params._adaptive_delta_explore = 0.35;
    early_params._adaptive_half_life = 50;
    early_params._dist_metric = DistanceMetricType::EMD;
    rgmin_trans_ = std::make_unique<gpr::optim::RgminStep>();
}

AtomicDimer::~AtomicDimer()
{
    // ~clear~ drops the borrowed pointer; the unique_ptr destructor
    // releases the owned GP (if any). External GPs are not touched.
    clear();
}

void AtomicDimer::attachExternalGP(
    gpr::GaussianProcessRegression* external_gp) noexcept
{
    if (external_gp != nullptr) {
        // Borrow: release any self-owned GP and point the access alias at
        // the caller's instance. ~initialize~ uses the borrowed GP when
        // ~owned_gpr_model_~ is empty.
        owned_gpr_model_.reset();
        gpr_model = external_gp;
        uses_external_gp_ = true;
    } else {
        // Self-owned path. ~initialize~ allocates and configures the GP.
        owned_gpr_model_ = std::make_unique<gpr::GaussianProcessRegression>();
        gpr_model = owned_gpr_model_.get();
        uses_external_gp_ = false;
    }
    if (wall_clock_limit_) gpr_model->setWallClockLimit(wall_clock_limit_);
}

void AtomicDimer::clear()
{
    if (rgmin_trans_) rgmin_trans_->forget();
    surrogate_spectrum_ = SurrogateSpectrum{};
    higher_order_restart_ = false;
    measured_negative_directions_.clear();
    measured_negative_reference_.resize(0, 0);
    index_search_directions_.resize(0, 0);
    last_certificate_hessian_.resize(0, 0);
    last_certificate_positions_.resize(0, 0);
    pending_flat_direction_.resize(0);
    pending_flat_curvature_ = std::numeric_limits<double>::quiet_NaN();
    last_step_descends_measured_negative_ = false;
    atoms_config.clear();
    cell_dimensions[0].setZero();
    cell_dimensions[1].setZero();
    cell_dimensions[2].setZero();
    orient_init.resize(0, 0);

    middle_point_init.clear();
    image1.clear();
    all_obs.clear();
    refit_oracle_batch_.clear();
    curvature_requires_full_refit_ = false;
    N_obs_init = 0;

    E_zero_level.resize(0, 0);
    phase_history_.clear();
    first_surrogate_action_ = {};
    relaxation_termination_reason_ =
        DimerRelaxationTerminationReason::Unspecified;
    stop_citeria_dimer.clear();
    stop_citeria_gpr.clear();

    dimer_sep = 0.;

    max_iter_init_rot.setZero();
    max_iter_new_pairs.setZero();
    max_iter_relax_rot.setZero();

    evaluate_image1_each_phase_ = false;
    ratio_at_limit = 0;
    actdist_fro = 0.;
    num_bigiter_initparam = 0;
    num_bigiter_initloc = 0;

    configured_force_criterion_ = std::numeric_limits<double>::quiet_NaN();
    last_certificate_force_target_ = std::numeric_limits<double>::infinity();
    curvature_final = 0.;
    latest_mode_curvature_ = 0.;
    final_converged_ = false;
    totalIterations = 0;

    // Release the owned GP, if any; drop the borrowed pointer either way.
    // Construction and ~attachExternalGP~ establish the alias used by
    // ~initialize~.
    owned_gpr_model_.reset();
    gpr_model = nullptr;
    uses_external_gp_ = false;
    preserve_seed_kernel_ = false;
    accurate_potential_seconds_ = 0.0;
    gp_optimize_seconds_ = 0.0;
    gp_predict_seconds_ = 0.0;
    gp_predict_mean_seconds_ = 0.0;
    gp_predict_variance_seconds_ = 0.0;
    gp_mode_seconds_ = 0.0;
    gp_mode_calls_ = 0;
    gp_fixed_theta_refresh_seconds_ = 0.0;
    use_hssvd_analytic_curvature_ = false;
    inexact_curvature_logged_ = false;
    accurate_potential_calls_ = 0;
    gp_optimize_calls_ = 0;
    gp_predict_calls_ = 0;
    gp_predict_mean_calls_ = 0;
    gp_predict_variance_calls_ = 0;
    dedup_rejected_observations_ = 0;
    consecutive_degenerate_probes_ = 0;
    consecutive_uninformative_rotations_ = 0;
    fixed_theta_refresh_calls_ = 0;
    imspe_admitted_near_duplicate_observations_ = 0;
    all_obs_revision_ = 0;
    optimized_all_obs_revision_ = kUnoptimizedObservationRevision;
}

void AtomicDimer::applyLikelihoodNoiseFloorAfterRefit()
{
    if (gpr_model == nullptr) return;
    if (!std::isfinite(likelihood_noise_floor_sigma2_) ||
        !(likelihood_noise_floor_sigma2_ > 0.0)) {
        if (std::isfinite(gpr_model->externalLikelihoodNoiseVarianceFloor())) {
            (void)gpr_model->setExternalLikelihoodNoiseVarianceFloor(
                std::numeric_limits<double>::quiet_NaN(), all_obs);
        }
        return;
    }
    (void)gpr_model->setExternalLikelihoodNoiseVarianceFloor(
        likelihood_noise_floor_sigma2_, all_obs);
}

bool AtomicDimer::keepsAbsoluteEnergies() const noexcept
{
    return uses_external_gp_ || preserve_seed_kernel_ ||
           (gpr_model != nullptr && (gpr_model->getUseZBLPriorMean() ||
                                     gpr_model->getUseFFPriorMean()));
}

void AtomicDimer::reseedAttachedModelIfWarmStartInfeasible()
{
    // The attached model's fitted theta can sit outside the MAP amplitude
    // barrier of the dimer's own rows (the ceiling follows the rows'
    // signal-variance anchor); the optimizer then cannot move from it. A
    // seed derived from these rows is consistent by construction.
    if (!uses_external_gp_ || gpr_model == nullptr ||
        !gpr_model->lastWarmStartInfeasible())
        return;
    log_man << "Warm refit of the attached model started outside its MAP "
               "barrier (the fitted theta is infeasible for these rows); "
               "re-seeding the hyperparameters.\n";
    gpr_model->setHyperparameters(all_obs, atoms_config, true, true, true);
    optimizeGPRModel();
    applyLikelihoodNoiseFloorAfterRefit();
}

std::vector<bool> AtomicDimer::hyperparameterRowPool()
{
    // A handed-over archive spans a whole path; the farthest-point subset
    // the optimizer fits on then holds the path's ends and nothing near the
    // search. The rows that inform the hyperparameters of a local search
    // are the rows within its own footprint: every row this search
    // measured, and every seed row no farther (in the pair-distance metric
    // the admission rules use) from the last measured center than the
    // farthest of the search's own rows. The posterior itself is
    // conditioned on every row. Without a measured center or without own
    // rows the pool is empty and the optimizer selects as published.
    std::vector<bool> pool;
    if (!(preserve_seed_kernel_ || uses_external_gp_) ||
        hyperparameter_pool_reference_.rows() != 1 || N_obs_init <= 0 ||
        all_obs.R.rows() <= N_obs_init ||
        hyperparameter_pool_reference_.cols() != all_obs.R.cols())
        return pool;
    aux::Distance distance;
    gpr::FieldMatrixd dist;
    distance.dist_emd(hyperparameter_pool_reference_, all_obs.R, atoms_config,
                      dist);
    const Eigen::Index rows = all_obs.R.rows();
    if (dist.size() != rows || !dist.allFinite()) return pool;
    double radius = 0.0;
    for (Eigen::Index i = N_obs_init; i < rows; ++i)
        radius = std::max(radius, dist.data()[i]);
    pool.assign(static_cast<std::size_t>(rows), false);
    std::size_t members = 0;
    for (Eigen::Index i = 0; i < rows; ++i) {
        const bool member = i >= N_obs_init || dist.data()[i] <= radius;
        pool[static_cast<std::size_t>(i)] = member;
        if (member) ++members;
    }
    log_man << "Hyperparameter subset pool: " << members << " of " << rows
            << " rows within the search footprint (pair-distance radius "
            << radius << ").\n";
    return pool;
}

void AtomicDimer::synchronizeObservedData()
{
    broadcastObservation(all_obs);
#ifdef GPR_LINALG_SCALAPACK
    int rank = 0;
    int nprocs = 1;
    if (mpiWorld(rank, nprocs)) {
        // A broadcast preserves the root's evidence and fitted state. Only
        // a training-data mutation invalidates the posterior it supports.
        std::uint64_t revisions[] = {all_obs_revision_,
                                     optimized_all_obs_revision_,
                                     policy_retained_all_obs_revision_};
        MPI_Bcast(revisions, 3, MPI_UINT64_T, 0, MPI_COMM_WORLD);
        all_obs_revision_ = revisions[0];
        optimized_all_obs_revision_ = revisions[1];
        policy_retained_all_obs_revision_ = revisions[2];
    }
#endif
}

void AtomicDimer::updateVarianceSubsetFootprint(const std::vector<bool>& pool,
                                                bool preserve_support)
{
    if (!gpr_model->varianceSubsetFootprint()) return;
    std::vector<int> ids;
    if (preserve_support && !pool.empty()) {
        ids = gpr_model->varianceSubsetConfigurationIds();
        // Fixed-parameter conditioning retains the information represented
        // by its covariance. Empty identifiers select every training row.
        if (ids.empty()) return;
    }
    for (std::size_t i = 0; i < pool.size(); ++i)
        if (pool[i]) ids.push_back(static_cast<int>(i));
    gpr_model->setVarianceSubsetConfigurationIds(std::move(ids));
}

void AtomicDimer::setSecantHessianConfig(
    const gpr::optim::SecantHessianConfig& config)
{
    // BFGS only accepts positive-curvature pairs. Replacing a saddle model
    // with that positive-only range can erase its measured negative mode.
    if (config.seed_curvature &&
        config.method == gpr::optim::SecantHessianMethod::BFGS)
        throw std::invalid_argument(
            "saddle secant curvature seed does not support the BFGS method");
    secant_config_ = config;
    secant_hessian_ = gpr::optim::SecantHessian(config.method);
    secant_force_samples_.clear();
    secant_counts_ = {};
    secant_pairs_checked_ = 0;
    if (gpr_model != nullptr && !config.quadratic_prior_mean)
        gpr_model->clearSecantQuadraticPrior();
    if (!config.enabled()) return;
    for (Eigen::Index row = 0; row < all_obs.R.rows(); ++row) {
        if (row >= all_obs.E.rows() || all_obs.E.cols() < 1 ||
            row >= all_obs.G.rows() || all_obs.G.cols() != all_obs.R.cols())
            throw std::logic_error(
                "secant replay is missing a retained true force");
        gpr::optim::recordSecantObservation(
            secant_hessian_, all_obs.R.row(row).transpose(),
            all_obs.G.row(row).transpose(), all_obs.E(row, 0), secant_counts_);
        rememberSecantForceSample(all_obs.R.row(row).transpose(),
                                  all_obs.G.row(row).transpose(),
                                  all_obs.E(row, 0));
    }
}

gpr::optim::SecantCurvatureCounts AtomicDimer::secantCounts() const
{
    gpr::optim::SecantCurvatureCounts counts = secant_counts_;
    if (gpr_model != nullptr)
        counts.quadratic_mean_uses += gpr_model->secantQuadraticPriorUses();
    return counts;
}

void AtomicDimer::syncSecantQuadraticPrior()
{
    if (!secant_config_.quadratic_prior_mean || gpr_model == nullptr) return;
    if (!secant_hessian_.available() || !secant_hessian_.hasReferenceEnergy()) {
        gpr_model->clearSecantQuadraticPrior();
        return;
    }
    if (gpr_model->physicalPriorMeanActive()) {
        if (secant_force_samples_.empty())
            throw std::logic_error(
                "secant quadratic mean has no true-force stream to "
                "residualize");
        const gpr::optim::SecantHessian residual =
            gpr::optim::secantFittedToResidual(
                secant_config_.method, secant_force_samples_,
                [&](const Eigen::VectorXd& position, double& energy,
                    Eigen::VectorXd& gradient) {
                    if (!gpr_model->samplePhysicalPriorMean(position, energy,
                                                            gradient))
                        throw std::logic_error(
                            "secant quadratic mean lost its physical prior");
                });
        if (!residual.available() || !residual.hasReferenceEnergy()) {
            gpr_model->clearSecantQuadraticPrior();
            return;
        }
        gpr_model->setSecantQuadraticPrior(
            residual.referencePosition(), residual.referenceGradient(),
            residual.hessian(), residual.referenceEnergy());
        return;
    }
    gpr_model->setSecantQuadraticPrior(secant_hessian_.referencePosition(),
                                       secant_hessian_.referenceGradient(),
                                       secant_hessian_.hessian(),
                                       secant_hessian_.referenceEnergy());
}

void AtomicDimer::rememberSecantForceSample(const Eigen::VectorXd& position,
                                            const Eigen::VectorXd& gradient,
                                            double energy)
{
    if (!secant_config_.quadratic_prior_mean) return;
    gpr::optim::SecantForceSample sample;
    sample.position = position;
    sample.gradient = gradient;
    sample.energy = energy;
    secant_force_samples_.push_back(std::move(sample));
}

Eigen::VectorXd AtomicDimer::secantQuadraticHessianAction(
    const Eigen::VectorXd& direction) const
{
    if (gpr_model == nullptr || !gpr_model->secantQuadraticPriorActive())
        return Eigen::VectorXd::Zero(direction.size());
    return gpr_model->secantQuadraticHessian() * direction;
}

void AtomicDimer::recordTrueForceSecant(const gpr::Observation& observation,
                                        gpr::optim::SecantAccounting accounting)
{
    if (!secant_config_.enabled()) return;
    for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
        if (row >= observation.E.rows() || observation.E.cols() < 1 ||
            row >= observation.G.rows() ||
            observation.G.cols() != observation.R.cols())
            throw std::logic_error(
                "secant observation is missing a true force");
        gpr::optim::recordSecantObservation(
            secant_hessian_, observation.R.row(row).transpose(),
            observation.G.row(row).transpose(), observation.E(row, 0),
            secant_counts_, accounting);
        rememberSecantForceSample(observation.R.row(row).transpose(),
                                  observation.G.row(row).transpose(),
                                  observation.E(row, 0));
    }
}

void AtomicDimer::purchaseSecantConsistency(pot::PotentialWrapper& potential)
{
    if (!secant_config_.consistency_check || secant_probe_in_progress_) return;
    if (!secant_hessian_.available() ||
        secant_hessian_.pairs() <= secant_pairs_checked_ ||
        gpr_model == nullptr)
        return;
    const double length = secant_hessian_.lastDirection().norm();
    if (!(length > 0.0) || !std::isfinite(length))
        throw std::runtime_error(
            "secant consistency requested but the latest step is degenerate");
    const Eigen::VectorXd direction = secant_hessian_.lastDirection() / length;
    gpr::Coord at_reference(1, direction.size());
    at_reference.row(0) = secant_hessian_.referencePosition().transpose();
    Eigen::VectorXd posterior_action;
    if (!gpr_model->isDecomposedSuccessfully() &&
        !gpr_model->hasActivePosterior())
        return;
    if (!gpr_model->calculateMeanHessianVectorDispatched(
            at_reference, direction, posterior_action))
        throw std::runtime_error(
            "secant consistency requested but GP Hessian action is "
            "unavailable");
    const gpr::optim::SecantConsistency consistency =
        secant_hessian_.consistency(
            posterior_action, secant_config_.consistency_relative_tolerance);
    if (!consistency.available)
        throw std::runtime_error(
            "secant consistency requested but comparison is invalid");
    secant_pairs_checked_ = secant_hessian_.pairs();
    if (consistency.trusted) return;
    ++secant_counts_.consistency_rejections;
    if (secant_counts_.hvp_calls != 0) return;
    if (!(secant_config_.finite_difference_step > 0.0) ||
        !std::isfinite(secant_config_.finite_difference_step))
        throw std::invalid_argument(
            "secant finite-difference step must be positive");
    if (oracleBudgetSpent()) return;
    gpr::Observation probe;
    probe.R.resize(1, direction.size());
    probe.R.row(0) =
        (secant_hessian_.referencePosition() +
         secant_config_.finite_difference_step * consistency.direction)
            .transpose();
    secant_probe_in_progress_ = true;
    AccurateObservationResult measured{false, false};
    try {
        // This displacement is an explicitly purchased directional probe.
        // EMD deduplication is for archive rows and must not erase the HVP.
        measured = evaluateAccurateObservation(probe, potential,
                                               /*apply_emd_dedup=*/false);
    } catch (...) {
        secant_probe_in_progress_ = false;
        throw;
    }
    secant_probe_in_progress_ = false;
    if (!measured.measured || !probe.E.allFinite() || !probe.G.allFinite())
        return;
    ++secant_counts_.hvp_calls;
    if (!measured.appended) return;
    optimizeGPRModel();
}

void AtomicDimer::seedOrientationFromSecant(gpr::Coord& orient) const
{
    if (!secant_orientation_seed_) return;
    const bool has_orientation = orient.rows() >= 1 && orient.cols() > 0;
    const Eigen::VectorXd current =
        has_orientation ? Eigen::VectorXd(orient.row(0).transpose())
                        : Eigen::VectorXd();
    const gpr::optim::SecantSeed seed =
        gpr::optim::secantSeedDirection(secant_hessian_, current);
    if (seed.status != gpr::optim::SecantSeedStatus::Seeded) {
        std::cout << "[secant-seed] orientation keeps its direction: "
                  << gpr::optim::secantSeedStatusName(seed.status) << "\n";
        return;
    }
    orient.row(0) = (seed.direction * current.norm()).transpose();
}

void AtomicDimer::optimizeGPRModel()
{
    syncSecantQuadraticPrior();
    // The previous fit's curvature pairs are the opening Hessian when the
    // new rows stay inside the trust. Measured contradictions drop the
    // record inside the posterior check; this only asks for it.
    gpr_model->setRgminWarmStart(true);
    if (gpr_model->getSexpAtCovarianceFunction().usesManifoldChart()) {
        refreshGPRModelFixedTheta();
        markGPRModelOptimizedForObservedData();
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    const std::vector<bool> pool = hyperparameterRowPool();
    updateVarianceSubsetFootprint(pool);
    gpr_model->setOptimizationRowPool(pool);
    // The fit must see the measurements that requested it and the accepted
    // center. Geometric coverage alone can omit a short curvature stencil
    // or the center retained across several rejected trials.
    gpr::Coord required = refit_oracle_batch_.R;
    if (measured_trial_anchor_.rows() == 1 &&
        measured_trial_anchor_.cols() == all_obs.R.cols()) {
        const Eigen::Index rows = required.rows();
        required.conservativeResize(rows + 1, all_obs.R.cols());
        required.row(rows) = measured_trial_anchor_.row(0);
    }
    gpr_model->setOptimizationRequiredRows(std::move(required));
    struct FitRowsLease {
        gpr::GaussianProcessRegression& model;
        ~FitRowsLease()
        {
            model.clearOptimizationRowPool();
            model.clearOptimizationRequiredRows();
        }
    } fit_rows_lease{*gpr_model};
    if (std::isfinite(likelihood_noise_floor_sigma2_) &&
        likelihood_noise_floor_sigma2_ > 0.0) {
        (void)gpr_model->setExternalLikelihoodNoiseVarianceFloor(
            likelihood_noise_floor_sigma2_);
    } else if (std::isfinite(
                   gpr_model->externalLikelihoodNoiseVarianceFloor())) {
        (void)gpr_model->setExternalLikelihoodNoiseVarianceFloor(
            std::numeric_limits<double>::quiet_NaN());
    }
    gpr_model->optimize(all_obs);
    markGPRModelOptimizedForObservedData();
    if (!profile_phase_timing_) return;

    gp_optimize_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    ++gp_optimize_calls_;
}

void AtomicDimer::setTrainingPolicy(const gpr::policy::TrainingPolicy* policy)
{
    training_policy_owner_.reset();
    training_policy_ = policy;
}

void AtomicDimer::setTrainingPolicy(
    std::shared_ptr<const gpr::policy::TrainingPolicy> policy)
{
    training_policy_owner_ = std::move(policy);
    training_policy_ = training_policy_owner_.get();
}

bool AtomicDimer::policySuppressesAccurateCall(const gpr::Observation& obs,
                                               DimerOracleProbeRole role)
{
    if (training_policy_ == nullptr || gpr_model == nullptr ||
        gpr_model->failedOptim() || obs.R.rows() == 0 || obs.R.cols() == 0)
        return false;
    variance_probe_scratch_.R = obs.R;
    calculateApproximateVariance(variance_probe_scratch_);
    double energy_variance = std::numeric_limits<double>::quiet_NaN();
    double force_variance = std::numeric_limits<double>::quiet_NaN();
    if (variance_probe_scratch_.E.size() > 0 &&
        variance_probe_scratch_.E.allFinite()) {
        energy_variance = variance_probe_scratch_.E.cwiseAbs().maxCoeff();
    }
    if (variance_probe_scratch_.G.size() > 0) {
        force_variance = maxPredictiveForceVariance(variance_probe_scratch_.G,
                                                    convergence_force_norm);
    }
    const Eigen::VectorXd positions = obs.R.row(0).transpose();
    gpr::policy::SearchState state;
    state.kind = gpr::policy::SearchKind::Dimer;
    state.role = role == DimerOracleProbeRole::Midpoint
                     ? gpr::policy::OracleRole::DimerMidpoint
                     : gpr::policy::OracleRole::Unspecified;
    state.oracle_calls = static_cast<int>(getNumEvaluations());
    state.training_size = static_cast<int>(all_obs.R.rows());
    state.hyperparameter_refits = static_cast<int>(gp_optimize_calls_);
    state.posterior_variance = energy_variance;
    state.force_variance = force_variance;
    state.engine_would_call_oracle = true;
    state.positions = positions.data();
    state.n_coords = static_cast<int>(positions.size());
    state.gp = gpr_model;
    return !gpr::policy::consensusShouldCallOracle(*training_policy_, state);
}

bool AtomicDimer::policyRetainObservations()
{
    if (training_policy_ == nullptr || all_obs.R.rows() == 0) return false;
    if (policy_retained_owner_ == training_policy_ &&
        policy_retained_all_obs_revision_ == all_obs_revision_) {
        return false;
    }
    const int n = static_cast<int>(all_obs.R.rows());
    std::vector<Eigen::VectorXd> rows;
    rows.reserve(static_cast<std::size_t>(n));
    for (Eigen::Index row = 0; row < all_obs.R.rows(); ++row)
        rows.emplace_back(all_obs.R.row(row).transpose());
    const std::vector<int> keep =
        gpr::policy::consensusRetainTrainingRows(*training_policy_, rows);
    const std::vector<int> accepted =
        gpr::policy::canonicalizeRetainedIndices(keep, n);
    if (gpr::policy::indexListIsIdentity(accepted, n)) {
        policy_retained_owner_ = training_policy_;
        policy_retained_all_obs_revision_ = all_obs_revision_;
        return false;
    }
    retainObservationRows(accepted);
    policy_retained_owner_ = training_policy_;
    policy_retained_all_obs_revision_ = all_obs_revision_;
    return true;
}

void AtomicDimer::retainObservationRows(const std::vector<int>& accepted)
{
    gpr::Observation next;
    const Eigen::Index kept = static_cast<Eigen::Index>(accepted.size());
    const Eigen::Index dof = all_obs.R.cols();
    next.R.resize(kept, dof);
    next.E.resize(kept, all_obs.E.cols() > 0 ? all_obs.E.cols() : 1);
    next.G.resize(kept, all_obs.G.cols() > 0 ? all_obs.G.cols() : dof);
    for (Eigen::Index out = 0; out < kept; ++out) {
        const Eigen::Index row = accepted[static_cast<std::size_t>(out)];
        next.R.row(out) = all_obs.R.row(row);
        if (all_obs.E.rows() > row) next.E.row(out) = all_obs.E.row(row);
        if (all_obs.G.rows() > row) next.G.row(out) = all_obs.G.row(row);
    }
    // Harvest reads a prefix of length N_obs_init. That prefix is the
    // kept initial rows only when they still lead the new order.
    gpr::Index_t new_init = 0;
    bool seen_later = false;
    bool contiguous = true;
    for (const int index: accepted) {
        const bool initial = index < static_cast<int>(N_obs_init);
        if (initial && seen_later) {
            contiguous = false;
            break;
        }
        if (initial)
            ++new_init;
        else
            seen_later = true;
    }
    N_obs_init = contiguous ? new_init : 0;
    all_obs = std::move(next);
    markObservedDataChanged();
}

bool AtomicDimer::boundObservationsToTrajectory()
{
    const Eigen::Index rows = all_obs.R.rows();
    const Eigen::Index bound = static_cast<Eigen::Index>(max_observations_);
    if (bound <= 0 || rows <= bound || gpr_model == nullptr) return false;
    // Prune down to seven eighths of the bound so subsequent rows append to
    // the factor until the bound is reached again. When the GP kernel is
    // fitted, select the diverse subset by certified greedy MAP-DPP
    // conditioned on the latest configurations; otherwise fall back to
    // FPS-EMD (Goswami & Jonsson, ChemPhysChem 27 (2026),
    // doi:10.1002/cphc.202500730).
    const Eigen::Index target =
        std::max<Eigen::Index>(1, bound - std::max<Eigen::Index>(1, bound / 8));
    std::vector<int> raw_keep;
    bool used_dpp = false;
    if (gpr_model->hasBeenOptimized()) {
        std::vector<char> protected_rows(static_cast<std::size_t>(rows), 0);
        const Eigen::Index latest = std::min<Eigen::Index>(
            target, std::max<Eigen::Index>(
                        1, gpr_model->getOptimizationLatestPoints()));
        for (Eigen::Index r = rows - latest; r < rows; ++r) {
            protected_rows[static_cast<std::size_t>(r)] = 1;
        }
        raw_keep = gpr_model->selectDppObservationRows(
            all_obs, static_cast<int>(target), protected_rows);
        used_dpp = !raw_keep.empty();
    }
    if (!used_dpp) {
        raw_keep = gpr_model->farthestPointObservationRows(
            all_obs, static_cast<int>(target));
    }
    const std::vector<int> accepted = gpr::policy::canonicalizeRetainedIndices(
        raw_keep, static_cast<int>(rows));
    if (gpr::policy::indexListIsIdentity(accepted, static_cast<int>(rows)))
        return false;
    retainObservationRows(accepted);
    log_man << "Training set bound: kept " << accepted.size() << " of " << rows
            << " configurations (bound " << bound
            << (used_dpp ? ", latest then certified MAP-DPP).\n"
                         : ", latest then farthest in EMD).\n");
    return true;
}

void AtomicDimer::refitGPRModel(bool reinitialize,
                                const gpr::Observation& witness,
                                const gpr::Coord& mode,
                                bool measured_trial_rejected)
{
    syncSecantQuadraticPrior();
    const bool policy_pruned =
        training_policy_ != nullptr && policyRetainObservations();
    const bool bounded = boundObservationsToTrajectory();
    const bool pruned = policy_pruned || bounded;
    // A prune drops rows the current factor still describes. Rebuild at
    // the current theta before any early return, and keep the pending
    // measurement batch: it is not an index into all_obs.
    if (pruned && gpr_model != nullptr && all_obs.R.rows() > 0 &&
        gpr_model->hasBeenOptimized()) {
        gpr_model->invalidateTrainingFactorCache();
        gpr_model->updateModelWithFullData(all_obs);
        optimized_all_obs_revision_ = all_obs_revision_;
    }
    gpr_model->clearModeRefitHint();
    if (witness.R.rows() == 1 && witness.R.allFinite())
        hyperparameter_pool_reference_ = witness.R;
    // A handed-over kernel was fit on every row it came with. Test the
    // acquired forces against that posterior before choosing a correction
    // objective: agreement requires conditioning, not a parameter fit.
    // Measured curvature contradictions still require a full refit.
    const bool fitted_on_full_evidence =
        preserve_seed_kernel_ || uses_external_gp_;
    // A changed row set must not keep the pre-prune posterior and skip
    // the retrain decision the engine still wants.
    if (!pruned && !reinitialize && !curvature_requires_full_refit_ &&
        !measured_trial_rejected && fitted_on_full_evidence &&
        retainFittedKernelForConsistentRows()) {
        applyLikelihoodNoiseFloorAfterRefit();
        return;
    }
    bool restricted_refit = false;
    if (!reinitialize && !curvature_requires_full_refit_) {
        restricted_refit =
            gpr_model->activePosteriorRefitsEnabled()
                ? gpr_model->configureMinimumModeRefit(refit_oracle_batch_,
                                                       stop_citeria_dimer.force,
                                                       convergence_force_norm)
                : gpr_model->configureModeRefit(witness, mode,
                                                stop_citeria_dimer.force,
                                                convergence_force_norm);
    }
    log_man << "Dimer GP refit: measured rows " << refit_oracle_batch_.R.rows()
            << ", active correction "
            << gpr_model->hasPendingActivePosteriorRefit()
            << ", residual expansion "
            << gpr_model->hasPendingResidualModelRefit() << ", reinitialize "
            << reinitialize << ", curvature contradiction "
            << curvature_requires_full_refit_ << ", rejected force trial "
            << measured_trial_rejected << "\n";
    const Eigen::VectorXd theta_before = gpr_model->fittedKernelParameters();
    const double noise_before = gpr_model->likelihoodNoiseVariance();
    // Null path: reseed, then the stationarity refresh, then optimize.
    // A policy consults should_retrain_hyperparameters before reseeding so a
    // freeze keeps the existing theta and output transform intact and can
    // either extend or rebuild the factor according to should_rebuild_factor.
    if (training_policy_ == nullptr) {
        gpr_model->setHyperparameters(all_obs, atoms_config, reinitialize,
                                      reinitialize, reinitialize);
        const bool engine_optimizes =
            measured_trial_rejected ||
            gpr_model->hasPendingActivePosteriorRefit() ||
            gpr_model->hasPendingResidualModelRefit() || !restricted_refit ||
            !refreshGPRModelFixedThetaIfObjectiveStationary();
        if (engine_optimizes) optimizeGPRModel();
    } else {
        const bool unseeded = !gpr_model->isDecomposedSuccessfully() &&
                              !gpr_model->hasBeenOptimized();
        if (unseeded && all_obs.R.rows() > 0) {
            gpr_model->setHyperparameters(all_obs, atoms_config, reinitialize,
                                          reinitialize, reinitialize);
        }
        gpr::policy::SearchState state;
        state.kind = gpr::policy::SearchKind::Dimer;
        state.oracle_calls = static_cast<int>(getNumEvaluations());
        state.training_size = static_cast<int>(all_obs.R.rows());
        state.hyperparameter_refits = static_cast<int>(gp_optimize_calls_);
        state.engine_would_retrain = true;
        state.engine_would_rebuild_factor = true;
        state.gp = gpr_model;
        if (gpr::policy::consensusShouldRetrainHyperparameters(
                *training_policy_, state)) {
            if (!unseeded) {
                gpr_model->setHyperparameters(all_obs, atoms_config,
                                              reinitialize, reinitialize,
                                              reinitialize);
            }
            const bool engine_optimizes =
                measured_trial_rejected ||
                gpr_model->hasPendingActivePosteriorRefit() ||
                gpr_model->hasPendingResidualModelRefit() ||
                !restricted_refit ||
                !refreshGPRModelFixedThetaIfObjectiveStationary();
            if (engine_optimizes) optimizeGPRModel();
        } else {
            const bool rebuild = gpr::policy::consensusShouldRebuildFactor(
                *training_policy_, state);
            gpr_model->clearModeRefitHint();
            if (all_obs.R.rows() == 0) {
                gpr_model->invalidateTrainingFactorCache();
            } else {
                const bool own_model = !uses_external_gp_;
                if (!rebuild && own_model && !gpr_model->hasActivePosterior() &&
                    gpr_model->trainingFactorAppendable(all_obs.R.rows())) {
                    gpr_model->updateModelWithFullData(all_obs);
                    ++fixed_theta_refresh_calls_;
                } else if (!pruned || !gpr_model->isDecomposedSuccessfully()) {
                    if (rebuild) gpr_model->invalidateTrainingFactorCache();
                    gpr_model->updateModelWithFullData(all_obs);
                }
                markGPRModelOptimizedForObservedData();
            }
        }
    }
    gpr_model->clearModeRefitHint();
    applyLikelihoodNoiseFloorAfterRefit();
    reseedAttachedModelIfWarmStartInfeasible();
    recordContradictionRefitOutcome(theta_before, noise_before);
    curvature_requires_full_refit_ = false;
}

bool AtomicDimer::retainFittedKernelForConsistentRows()
{
    // The fitted kernel stays in force until a measured row contradicts the
    // posterior it was drawn against. The rows of the pending batch are the
    // measurements taken since that posterior was conditioned, so the test
    // runs before they enter it. A hyperparameter fit on the optimization
    // subset is the alternative; it discards the rows that anchor the
    // midpoint and, on a band archive, moved the amplitude by an order of
    // magnitude and planted negative transverse curvature at the seed. The
    // posterior itself is conditioned on every row either way.
    if (gpr_model == nullptr || all_obs.R.rows() == 0 ||
        !gpr_model->hasBeenOptimized())
        return false;
    // A repeated observation can leave the fitted evidence unchanged.
    // With no pending rows, the conditioned model needs no further fit.
    if (refit_oracle_batch_.R.rows() == 0 &&
        hasOptimizedCurrentObservedData() &&
        gpr_model->isDecomposedSuccessfully())
        return true;
    using Verdict = gpr::GaussianProcessRegression::MeasuredRowVerdict;
    // The rows are judged against the variance the last measured trial
    // calibrated, the same calibration the next walk stops on.
    double force_error = 0.0, force_sd = 0.0, evidence_nats = 0.0;
    const Verdict verdict = gpr_model->measuredRowsAgreeWithPosterior(
        refit_oracle_batch_, convergence_force_norm, &force_error, &force_sd,
        &evidence_nats, trial_variance_calibration_);
    if (verdict == Verdict::Unmeasurable) {
        if (gpr_model->isDecomposedSuccessfully()) return false;
        // A fitted kernel without a conditioned posterior: the archive
        // handoff. Its evidence fit is the model for these rows.
        refreshGPRModelFixedTheta();
        if (!gpr_model->isDecomposedSuccessfully()) return false;
        markGPRModelOptimizedForObservedData();
        log_man << "Fixed-theta refresh: conditioned the fitted kernel on "
                << all_obs.R.rows() << " rows.\n";
        return true;
    }
    log_man << "Fixed-theta refresh: measured rows "
            << refit_oracle_batch_.R.rows() << ", force error " << force_error
            << (verdict == Verdict::Consistent ? " within" : " exceeds")
            << " posterior force uncertainty " << force_sd
            << " (variance calibration " << trial_variance_calibration_
            << ", evidence " << evidence_nats << " nats)"
            << (verdict == Verdict::Consistent
                    ? "; retaining the fitted kernel.\n"
                    : "; refitting hyperparameters.\n");
    if (verdict != Verdict::Consistent) {
        if (contradictionRefitWouldBeFutile(evidence_nats)) {
            log_man << "Fixed-theta refresh: the last refit of a contradiction "
                       "of "
                    << futile_refit_evidence_nats_
                    << " nats returned the same hyperparameters; a "
                       "contradiction of "
                    << evidence_nats
                    << " nats conditions the fitted kernel instead.\n";
            refreshGPRModelFixedTheta();
            if (!gpr_model->isDecomposedSuccessfully()) return false;
            markGPRModelOptimizedForObservedData();
            return true;
        }
        pending_contradiction_evidence_nats_ = evidence_nats;
        return false;
    }
    refreshGPRModelFixedTheta();
    if (!gpr_model->isDecomposedSuccessfully()) return false;
    markGPRModelOptimizedForObservedData();
    return true;
}

bool AtomicDimer::contradictionRefitWouldBeFutile(double evidence_nats) const
{
    // The guard holds while a contradiction is no stronger than twice the
    // one whose refit changed nothing: the kernel the fit returns is the
    // kernel already conditioned, so the fit buys a full rebuild of the
    // same posterior. A contradiction beyond that margin is new evidence
    // and refits.
    return std::isfinite(futile_refit_evidence_nats_) && gpr_model != nullptr &&
           gpr_model->likelihoodNoiseVariance() ==
               futile_refit_noise_variance_ &&
           std::isfinite(evidence_nats) &&
           evidence_nats <= 2.0 * futile_refit_evidence_nats_;
}

void AtomicDimer::recordContradictionRefitOutcome(
    const Eigen::VectorXd& theta_before, double noise_before)
{
    const double evidence = pending_contradiction_evidence_nats_;
    pending_contradiction_evidence_nats_ =
        std::numeric_limits<double>::quiet_NaN();
    const Eigen::VectorXd theta_after = gpr_model->fittedKernelParameters();
    const double noise_after = gpr_model->likelihoodNoiseVariance();
    // A changed likelihood variance changes the posterior even when the
    // kernel parameters stay fixed. This includes noise-floor adjustments.
    if (theta_after.size() == 0 || theta_after.size() != theta_before.size() ||
        !theta_after.allFinite() || !theta_before.allFinite() ||
        !std::isfinite(noise_after) || noise_after < 0.0 ||
        noise_after != noise_before) {
        futile_refit_evidence_nats_ = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    // A shift the optimizer's own step tolerance calls no move.
    const double step_tolerance = gpr_model->fitStepTolerance();
    const double unchanged_shift =
        std::isfinite(step_tolerance) && step_tolerance > 0.0 ? step_tolerance
                                                              : 1e-3;
    const double shift = (theta_after - theta_before).cwiseAbs().maxCoeff();
    if (shift > unchanged_shift) {
        futile_refit_evidence_nats_ = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    // A fit for another reason that left the hyperparameters where they
    // were leaves the guard as it stands.
    if (!std::isfinite(evidence)) return;
    futile_refit_evidence_nats_ = evidence;
    futile_refit_noise_variance_ = noise_after;
    log_man << "Dimer GP refit: a contradiction of " << evidence
            << " nats refit the hyperparameters to within " << shift
            << " of their previous values; the next contradiction of that "
               "size conditions the fitted kernel instead.\n";
}

void AtomicDimer::refreshGPRModelFixedTheta()
{
    if (gpr_model == nullptr || all_obs.R.rows() == 0) return;
    const auto start = std::chrono::steady_clock::now();
    // The uncertainty subset follows measured geometry even when the kernel
    // parameters stay fixed. Conditional factors must use that same subset.
    if (gpr_model->varianceSubsetFootprint())
        updateVarianceSubsetFootprint(hyperparameterRowPool(), true);
    // Rows appended to a fitted, factorized posterior condition it in the
    // cost of their own count; the dense factorization is rebuilt only when
    // the fitted prefix no longer matches (rows coalesced or replaced). A
    // rebuild on every phase was the O(n^3) term that grew with every
    // measurement.
    // A session model attached by a band burst keeps the band's own
    // factorization contract: the burst may not leave an active posterior
    // on it that the band's refits and Hessian shortcuts then have to
    // honour. The dimer's own model conditions incrementally.
    const bool own_model = !uses_external_gp_;
    // A live distributed factor that the new rows extend is appended to at
    // O(n^2 k); the active correction is then empty and its next fit
    // starts from the rows of one outer, which keeps the correction's
    // objective from growing with the outer count.
    if (own_model && !gpr_model->hasActivePosterior() &&
        gpr_model->trainingFactorAppendable(all_obs.R.rows())) {
        gpr_model->updateModelWithFullData(all_obs);
    } else if (!gpr_model->refreshActivePosterior(all_obs) &&
               !(own_model &&
                 gpr_model->conditionActivePosterior(all_obs, nullptr)))
        gpr_model->updateModelWithFullData(all_obs);
    ++fixed_theta_refresh_calls_;
    if (!profile_phase_timing_) return;

    gp_fixed_theta_refresh_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
}

bool AtomicDimer::refreshGPRModelFixedThetaIfObjectiveStationary()
{
    if (gpr_model == nullptr || all_obs.R.rows() == 0) return false;
    if (!gpr_model->objectiveStationaritySkipMayBeActive()) return false;
    if (!gpr_model->usesFullObservationForHyperparameterOptimization(all_obs))
        return false;

    const auto start = std::chrono::steady_clock::now();
    double shift_norm = std::numeric_limits<double>::infinity();
    const bool refreshed =
        gpr_model->refreshFullDataPosteriorIfObjectiveStationary(all_obs,
                                                                 &shift_norm);
    if (!refreshed) return false;
    if (gpr_model->varianceSubsetFootprint())
        updateVarianceSubsetFootprint(hyperparameterRowPool(), true);

    markGPRModelOptimizedForObservedData();
    ++fixed_theta_refresh_calls_;
    if (!profile_phase_timing_) return true;

    gp_fixed_theta_refresh_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    return true;
}

void AtomicDimer::calculateApproximatePotential(gpr::Observation& obs)
{
    const auto start = std::chrono::steady_clock::now();
    {
        gpr::ScopedPredictTimer predict_timer;
        gpr_model->calculatePotentialDispatched(obs);
        if (local_potential_reference_ != nullptr) {
            auto& reference = *local_potential_reference_;
            const auto& measured = *reference.measured;
            if (reference.factor_epoch != gpr_model->factorEpoch()) {
                reference.prediction.R = measured.R;
                ++gpr::PhaseTimers::predict_count;
                gpr_model->calculatePotentialDispatched(reference.prediction);
                reference.factor_epoch = gpr_model->factorEpoch();
            }
            const auto& predicted = reference.prediction;
            const Eigen::RowVectorXd gradient_shift =
                measured.G.row(0) - predicted.G.row(0);
            const double reference_energy =
                measured.E.size() == 1 ? measured.E(0, 0) : predicted.E(0, 0);
            for (Eigen::Index row = 0; row < obs.R.rows(); ++row) {
                const double energy_change = obs.E(0, row) - predicted.E(0, 0);
                obs.E(0, row) =
                    reference_energy + energy_change +
                    (obs.R.row(row) - measured.R.row(0)).dot(gradient_shift);
                obs.G.row(row) = gpr::optim::consistentGradientPrediction(
                    measured.G.row(0), predicted.G.row(0), obs.G.row(row));
            }
        }
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    gp_predict_seconds_ += seconds;
    gp_predict_mean_seconds_ += seconds;
    ++gp_predict_calls_;
    ++gp_predict_mean_calls_;
}

void AtomicDimer::calculateApproximateVariance(gpr::Observation& obs)
{
    const auto start = std::chrono::steady_clock::now();
    {
        gpr::ScopedPredictTimer predict_timer;
        gpr_model->calculateVarianceDispatched(obs);
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    gp_predict_seconds_ += seconds;
    gp_predict_variance_seconds_ += seconds;
    ++gp_predict_calls_;
    ++gp_predict_variance_calls_;
}

void AtomicDimer::logPhaseTimingSummary(double elapsed_seconds)
{
    if (!profile_phase_timing_) return;

    const double search_control_seconds =
        elapsed_seconds - accurate_potential_seconds_ - gp_optimize_seconds_ -
        gp_fixed_theta_refresh_seconds_ - gp_predict_seconds_ -
        gp_mode_seconds_;

    log_man << "Phase timing summary:\n";
    log_man << " Accurate potential: " << accurate_potential_seconds_ << "s"
            << " across " << accurate_potential_calls_ << " calls\n";
    log_man << " GP optimize: " << gp_optimize_seconds_ << "s"
            << " across " << gp_optimize_calls_ << " calls\n";
    log_man << " GP fixed-theta refresh: " << gp_fixed_theta_refresh_seconds_
            << "s across " << fixed_theta_refresh_calls_ << " calls\n";
    log_man << " GP predict: " << gp_predict_seconds_ << "s"
            << " across " << gp_predict_calls_ << " calls\n";
    log_man << " GP mode: " << gp_mode_seconds_ << "s across " << gp_mode_calls_
            << " calls\n";
    log_man << "   mean: " << gp_predict_mean_seconds_ << "s across "
            << gp_predict_mean_calls_ << " calls\n";
    log_man << "   variance: " << gp_predict_variance_seconds_ << "s across "
            << gp_predict_variance_calls_ << " calls\n";
    if (gpr_model != nullptr) gpr_model->logProfileSplitSummary();
    log_man << " Variance-gated skips: " << variance_skipped_accurate_calls_
            << "\n";
    log_man << " IMSPE soft skips: " << imspe_soft_skipped_calls_ << "\n";
    log_man << " IMSPE EMD-gray admissions: "
            << imspe_admitted_near_duplicate_observations_ << "\n";
    log_man << " Active-frozen-set changes: " << active_set_change_count_
            << " (final active frozen atoms: " << active_frozen_count_ << ")\n";
    log_man << " Search control / geometry: " << search_control_seconds
            << "s\n";
}

bool AtomicDimer::isAtomsConfigurationCorrect()
{
    bool res = true;

    if (atoms_config.atoms_froz_active.type.size() == 0) {
        res = false;
    }
    if (atoms_config.atoms_mov.positions.size() ==
        atoms_config.positions.size()) {
        res = true;
    }

    return res;
}

void AtomicDimer::updateLocation(const gpr::Coord orient,
                                 const gpr::Coord& middle_point,
                                 gpr::Coord& new_point)
{
    new_point = middle_point + orient * dimer_sep;
}

bool AtomicDimer::isFinalConvergenceReached(
    const gpr::Observation& middle_point, const double stop_criteria)
{
    const double max_value = forceNormForConvergence(middle_point);

    if (max_value < stop_criteria) return true;
    log_man << "Current Max is " << max_value;
    if (project_rigid_modes_for_convergence_ && middle_point.G.rows() > 0) {
        const double raw_value = forceNormForConvergence(middle_point.G.row(0));
        if (std::isfinite(raw_value) && raw_value != max_value) {
            log_man << " (raw including rigid gauge modes " << raw_value << ")";
        }
    }
    log_man << "\n";

    return false;
}

bool AtomicDimer::recordMeasuredModeCertificate(
    const gpr::Observation& midpoint, const gpr::Coord& orientation,
    const gpr::Observation& endpoint)
{
    latest_mode_curvature_ = std::numeric_limits<double>::quiet_NaN();
    latest_mode_curvature_resolution_ = 0.0;
    final_rotation_omega_ = std::numeric_limits<double>::infinity();
    final_rotation_residual_ = std::numeric_limits<double>::infinity();
    measured_rotation_stationary_ = false;
    if (orientation.rows() != 1 || orientation.cols() == 0 ||
        midpoint.G.rows() != 1 || endpoint.G.rows() != 1 ||
        midpoint.G.cols() != orientation.cols() ||
        endpoint.G.cols() != orientation.cols() || !orientation.allFinite() ||
        !midpoint.G.allFinite() || !endpoint.G.allFinite())
        return false;

    dimer::Dimer measured(dimer_sep, is_subsystem(atoms_config));
    Eigen::MatrixXd physical;
    if (std::isfinite(transition_param.rotrem_thresh)) {
        physical = gpr::optim::physicalCurvatureBasis(
            midpoint.R, atoms_config, project_measured_rotations_,
            gpr::optim::RigidMotionMetric::Cartesian);
        measured.setRotationBasis(physical);
    }
    gpr::Coord gradients = midpoint.G;
    gpr::field::appendRows(gradients, endpoint.G);
    latest_mode_curvature_ =
        measured.calculateCurvature(gradients, orientation);
    gpr::Coord rotational_force;
    measured.rotateForce(gradients, orientation, rotational_force);
    const double angle = measured.estimateRotationalAngle(
        orientation, gradients, rotational_force);
    if (!std::isfinite(angle)) {
        latest_mode_curvature_ = std::numeric_limits<double>::quiet_NaN();
        return false;
    }
    final_rotation_omega_ = angle;
    // The measured eigen-residual of the mode in force units: the gradient
    // difference across the dimer with its axial part removed, |(g1 - g0)
    // - v (v . (g1 - g0))| = |H v - c v| h at separation h. The rotation
    // angle divides this residual by the curvature; the residual sequence
    // over measured rotations at one midpoint tells whether rotating still
    // resolves the mode or has reached what the measurements resolve.
    final_rotation_residual_ = std::numeric_limits<double>::infinity();
    {
        const Eigen::RowVectorXd axis =
            orientation.row(0) / std::max(orientation.row(0).norm(),
                                          std::numeric_limits<double>::min());
        Eigen::RowVectorXd difference = endpoint.G.row(0) - midpoint.G.row(0);
        difference -= axis * axis.dot(difference);
        if (physical.rows() > 0)
            difference =
                (physical * (physical.transpose() * difference.transpose()))
                    .transpose()
                    .eval();
        const double residual = forceNormForConvergence(difference);
        if (std::isfinite(residual)) final_rotation_residual_ = residual;
    }
    last_measured_mode_action_ =
        (endpoint.G.row(0) - midpoint.G.row(0)).transpose() / dimer_sep;
    return measuredModeIsCertified();
}

bool AtomicDimer::recordAnalyticModeCertificate(
    const gpr::Observation& midpoint, const gpr::Coord& orientation,
    const Eigen::VectorXd& hv)
{
    latest_mode_curvature_ = std::numeric_limits<double>::quiet_NaN();
    latest_mode_curvature_resolution_ = 0.0;
    final_rotation_omega_ = std::numeric_limits<double>::infinity();
    final_rotation_residual_ = std::numeric_limits<double>::infinity();
    measured_rotation_stationary_ = false;
    last_measured_mode_action_.resize(0);
    if (orientation.rows() != 1 || orientation.cols() == 0 ||
        hv.size() != orientation.cols() || !orientation.allFinite() ||
        !hv.allFinite() || !(std::isfinite(dimer_sep) && dimer_sep > 0.0))
        return false;

    const double axis_norm = orientation.row(0).norm();
    if (!(axis_norm > 0.0) || !std::isfinite(axis_norm)) return false;
    const Eigen::VectorXd axis = orientation.row(0).transpose() / axis_norm;

    Eigen::MatrixXd physical;
    if (std::isfinite(transition_param.rotrem_thresh)) {
        physical = gpr::optim::physicalCurvatureBasis(
            midpoint.R, atoms_config, project_measured_rotations_,
            gpr::optim::RigidMotionMetric::Cartesian);
    }

    const double curvature = axis.dot(hv);
    Eigen::VectorXd perp = hv - curvature * axis;
    if (physical.rows() > 0) {
        if (physical.cols() == 0)
            perp.setZero();
        else
            perp = physical * (physical.transpose() * perp);
    }
    const double torque =
        2.0 * gpr::safemath::blueNorm2(perp.data(),
                                       static_cast<std::size_t>(perp.size()));
    gpr::neb::RgsaddleClient::requireCompatible();
    double angle = std::numeric_limits<double>::quiet_NaN();
    if (rgsaddle_dimer_trial_angle(torque, curvature, &angle) != RGSADDLE_OK ||
        !std::isfinite(angle))
        return false;

    latest_mode_curvature_ = curvature;
    latest_mode_curvature_resolution_ = 0.0;
    final_rotation_omega_ = angle;
    const double residual =
        dimer_sep * forceNormForConvergence(perp.transpose());
    if (std::isfinite(residual)) final_rotation_residual_ = residual;
    last_measured_mode_action_ = hv;
    return measuredModeIsCertified();
}

bool AtomicDimer::measuredModeIsCertified() const noexcept
{
    const double angle_tolerance = stop_citeria_dimer.angle_rotation;
    // A negative curvature within its own truncation estimate is not a
    // certified negative (17_claisen: -0.007 at the escape dimer's end,
    // the validation stencil found no negative mode).
    if (!std::isfinite(latest_mode_curvature_) ||
        !(latest_mode_curvature_ < -latest_mode_curvature_resolution_))
        return false;
    const bool angle_certified =
        std::isfinite(angle_tolerance) &&
        (angle_tolerance <= 0.0 || (std::isfinite(final_rotation_omega_) &&
                                    final_rotation_omega_ <= angle_tolerance));
    // The force residual is h * (H v - c v). It can fall below the
    // translational force tolerance solely by reducing the separation h,
    // with no improvement in orientation. Resolution-limited acceptance
    // requires the measured rotation sequence to stop improving.
    return angle_certified || measured_rotation_stationary_;
}

bool AtomicDimer::terminalModeIsReady() const noexcept
{
    return measuredModeIsCertified() ||
           (external_terminal_certificate_ &&
            std::isfinite(latest_mode_curvature_) &&
            latest_mode_curvature_ < -latest_mode_curvature_resolution_);
}

void AtomicDimer::refineMeasuredModeCurvature(const gpr::Observation& midpoint,
                                              const gpr::Coord& orientation,
                                              pot::PotentialWrapper& potential,
                                              double surrogate_curvature)
{
    latest_mode_curvature_resolution_ = 0.0;
    if (gpr::optim::curvatureResolvedBySurrogate(latest_mode_curvature_,
                                                 surrogate_curvature))
        return;
    if (orientation.rows() != 1 || midpoint.G.rows() != 1 ||
        midpoint.G.cols() != orientation.cols() ||
        !(std::isfinite(dimer_sep) && dimer_sep > 0.0))
        return;
    const Eigen::RowVectorXd axis =
        orientation.row(0) /
        std::max(orientation.row(0).norm(), std::numeric_limits<double>::min());
    if (potential.hasHvp()) {
        Eigen::VectorXd hv;
        if (evaluateAccurateHvp(midpoint.R.row(0).transpose(), axis.transpose(),
                                potential, hv) &&
            hv.size() == orientation.cols() && hv.allFinite()) {
            const double at_h = latest_mode_curvature_;
            latest_mode_curvature_ = axis.dot(hv);
            latest_mode_curvature_resolution_ = 0.0;
            last_measured_mode_action_ = hv;
            log_man << "Measured mode curvature refined (analytic HVP): "
                    << at_h << " -> " << latest_mode_curvature_
                    << " (surrogate " << surrogate_curvature << ").\n";
            return;
        }
    }
    gpr::Observation far_image;
    far_image.R = midpoint.R + 2.0 * dimer_sep * axis;
    evaluateAccurateEnergyAndForce(far_image, potential,
                                   /*apply_emd_dedup=*/false);
    broadcastObservation(far_image);
    synchronizeObservedData();
    if (!far_image.G.allFinite() || far_image.G.cols() != orientation.cols())
        return;
    const double at_2h =
        axis.dot(far_image.G.row(0) - midpoint.G.row(0)) / (2.0 * dimer_sep);
    const double at_h = latest_mode_curvature_;
    latest_mode_curvature_ =
        gpr::optim::richardsonForwardExtrapolate(at_h, at_2h);
    latest_mode_curvature_resolution_ =
        std::abs(gpr::optim::richardsonForwardTruncation(at_h, at_2h));
    log_man << "Measured mode curvature refined: " << at_h
            << " at the dimer separation, " << at_2h << " at twice it, "
            << latest_mode_curvature_
            << " extrapolated with truncation "
               "estimate "
            << latest_mode_curvature_resolution_ << " (surrogate "
            << surrogate_curvature << ").\n";
}

bool AtomicDimer::refineMeasuredMode(const gpr::Observation& midpoint,
                                     gpr::Coord& orientation,
                                     pot::PotentialWrapper& potential)
{
    const Eigen::Index dimension = midpoint.R.cols();
    if (midpoint.R.rows() != 1 || midpoint.G.rows() != 1 ||
        midpoint.G.cols() != dimension || orientation.rows() != 1 ||
        orientation.cols() != dimension || !midpoint.R.allFinite() ||
        !midpoint.G.allFinite() || !orientation.allFinite() ||
        !(std::isfinite(dimer_sep) && dimer_sep > 0.0))
        throw std::runtime_error("invalid measured terminal rotation");
    Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(dimension, dimension);
    if (std::isfinite(transition_param.rotrem_thresh))
        physical = gpr::optim::physicalCurvatureBasis(
            midpoint.R, atoms_config, project_measured_rotations_,
            gpr::optim::RigidMotionMetric::Cartesian);
    if (physical.cols() == 0) return false;
    const auto same = [](const auto& first, const auto& second) {
        return first.rows() == second.rows() && first.cols() == second.cols() &&
               (first.array() == second.array()).all();
    };
    const bool reset = measured_rotation_basis_.cols() == 0 ||
                       !same(midpoint.R, measured_rotation_reference_.R) ||
                       !same(midpoint.G, measured_rotation_reference_.G) ||
                       dimer_sep != measured_rotation_separation_ ||
                       !same(physical, measured_rotation_physical_);
    if (reset) {
        measured_rotation_reference_ = midpoint;
        measured_rotation_separation_ = dimer_sep;
        measured_rotation_physical_ = physical;
        measured_rotation_basis_.resize(dimension, 0);
        measured_rotation_actions_.resize(dimension, 0);
    }
    auto& basis = measured_rotation_basis_;
    auto& actions = measured_rotation_actions_;
    const auto project = [&](const Eigen::VectorXd& vector) -> Eigen::VectorXd {
        return physical * (physical.transpose() * vector);
    };
    if (potential.hasHvp()) {
        const auto append_action = [&](const Eigen::VectorXd& direction,
                                       const Eigen::VectorXd& hv) {
            const Eigen::Index column = basis.cols();
            basis.conservativeResize(Eigen::NoChange, column + 1);
            actions.conservativeResize(Eigen::NoChange, column + 1);
            basis.col(column) = direction;
            actions.col(column) = project(hv);
        };
        const auto eval_hvp = [&](const Eigen::VectorXd& dir) {
            Eigen::VectorXd hv;
            if (!evaluateAccurateHvp(midpoint.R.row(0).transpose(), dir,
                                     potential, hv))
                throw std::runtime_error(
                    "measured terminal analytic HVP failed");
            return hv;
        };
        // Clear stale displaced endpoint so callers know this mode was
        // certified by analytic HVP rather than an explicit image1 probe.
        image1 = gpr::Observation();
        if (reset) {
            Eigen::VectorXd axis = project(orientation.row(0).transpose());
            const double norm = axis.stableNorm();
            if (!(norm > 0.0) || !std::isfinite(norm)) return false;
            axis /= norm;
            orientation = axis.transpose();
            const Eigen::VectorXd hv = eval_hvp(axis);
            append_action(axis, hv);
            broadcastDenseMatrix(orientation);
            return recordAnalyticModeCertificate(midpoint, orientation, hv);
        }
        const Eigen::VectorXd last_action =
            last_measured_mode_action_.size() == dimension
                ? last_measured_mode_action_
                : (actions.cols() > 0
                       ? Eigen::VectorXd(actions.col(actions.cols() - 1))
                       : Eigen::VectorXd::Zero(dimension));
        const Eigen::VectorXd direction =
            gpr::optim::measuredModeExpansion(basis, physical, last_action);
        if (direction.size()) {
            const Eigen::VectorXd hv = eval_hvp(direction);
            append_action(direction, hv);
        }
        const auto spectrum =
            gpr::optim::analyzeMeasuredCurvature(basis, actions);
        if (!spectrum.valid)
            throw std::runtime_error("measured terminal Ritz solve failed");
        Eigen::VectorXd proposed = spectrum.modes.col(0).normalized();
        if (proposed.dot(orientation.row(0).transpose()) < 0.0)
            proposed *= -1.0;
        orientation = proposed.transpose();
        const Eigen::VectorXd hv = eval_hvp(proposed);
        broadcastDenseMatrix(orientation);
        return recordAnalyticModeCertificate(midpoint, orientation, hv);
    }
    const auto evaluate = [&](gpr::Observation& candidate) {
        if (!evaluateAccurateProbe(candidate, potential))
            throw std::runtime_error("measured terminal dimer rotation failed");
    };
    const auto append = [&](const Eigen::VectorXd& direction,
                            const gpr::Observation& endpoint) {
        const Eigen::Index column = basis.cols();
        basis.conservativeResize(Eigen::NoChange, column + 1);
        actions.conservativeResize(Eigen::NoChange, column + 1);
        basis.col(column) = direction;
        actions.col(column) = project(
            (endpoint.G.row(0) - midpoint.G.row(0)).transpose() / dimer_sep);
    };
    const auto certify = [&]() {
        broadcastDenseMatrix(orientation);
        broadcastObservation(image1);
        synchronizeObservedData();
        return recordMeasuredModeCertificate(midpoint, orientation, image1);
    };
    if (reset) {
        Eigen::VectorXd axis = project(orientation.row(0).transpose());
        const double norm = axis.stableNorm();
        if (!(norm > 0.0) || !std::isfinite(norm)) return false;
        axis /= norm;
        orientation = axis.transpose();
        const gpr::Coord location = midpoint.R + dimer_sep * orientation;
        if (!dimerGeometriesCoincide(image1.R, location) ||
            image1.G.rows() != 1 || image1.G.cols() != dimension ||
            !image1.G.allFinite()) {
            image1.R = location;
            evaluate(image1);
            append(axis, image1);
            return certify();
        }
        append(axis, image1);
    }
    // Reorthogonalized residual expansion retains every measured direction
    // at this geometry. Finite differences need not form a symmetric linear
    // map: its symmetric projection proposes a mode, never a certificate.
    const Eigen::VectorXd direction = gpr::optim::measuredModeExpansion(
        basis, physical,
        (image1.G.row(0) - midpoint.G.row(0)).transpose() / dimer_sep);
    if (direction.size()) {
        gpr::Observation endpoint;
        endpoint.R = midpoint.R + dimer_sep * direction.transpose();
        evaluate(endpoint);
        append(direction, endpoint);
    }
    const auto spectrum = gpr::optim::analyzeMeasuredCurvature(basis, actions);
    if (!spectrum.valid)
        throw std::runtime_error("measured terminal Ritz solve failed");
    Eigen::VectorXd proposed = spectrum.modes.col(0).normalized();
    if (proposed.dot(orientation.row(0).transpose()) < 0.0) proposed *= -1.0;
    orientation = proposed.transpose();
    const gpr::Coord location = midpoint.R + dimer_sep * orientation;
    if (!dimerGeometriesCoincide(image1.R, location)) {
        image1.R = location;
        evaluate(image1);
    }
    return certify();
}

bool AtomicDimer::resolveAdditionalNegativeMode(
    const gpr::Observation& midpoint, const gpr::Coord& orientation,
    pot::PotentialWrapper& potential, gpr::Observation& recovery,
    gpr::Coord* measured_mode, bool complete_stencil_follows)
{
    last_certificate_probe_calls_ = 0;
    recovery = midpoint;
    if (measured_mode) measured_mode->resize(0, 0);
    if (!want_second_negative_mode_) return true;

    // The curvature hint belongs to this terminal geometry, including a
    // midpoint reached by measured rotation rather than GP translation.
    const auto mode = estimateLowestModeAndCurvatureFromGP(
        midpoint.R, &orientation, SurrogateSpectrumRequest::Spectrum);
    if (mode.first.size() != midpoint.R.size() || !std::isfinite(mode.second)) {
        curvature_requires_full_refit_ = true;
        return false;
    }
    // The GP sign does not certify the true transverse curvature. A system
    // with one physical degree of freedom has no transverse mode to test.
    if (additional_mode_.size() == 0) return true;

    const Eigen::MatrixXd physical =
        gpr::optim::physicalCurvatureBasis(midpoint.R, atoms_config);
    Eigen::VectorXd axis = orientation.row(0).transpose().normalized();
    Eigen::VectorXd transverse = additional_mode_;
    const Eigen::MatrixXd transported = gpr::optim::transportPhysicalDirections(
        index_search_directions_, physical);
    if (transported.cols() == 2) {
        axis = transported.col(0);
        transverse = transported.col(1);
    } else {
        // Every stencil direction belongs to the physical subspace at this
        // midpoint. Omitting masses selects the Euclidean metric; it does
        // not retain rigid components from the dimer orientation.
        const double projection_roundoff =
            8.0 * std::numeric_limits<double>::epsilon() * physical.rows();
        const Eigen::VectorXd projected_axis =
            physical * (physical.transpose() * axis);
        // Preserve an already physical direction within projection roundoff.
        // Re-expressing it through the basis can rotate a nearly degenerate
        // complement and perturb an owned stencil's curvature evidence.
        if (!projected_axis.allFinite() ||
            (projected_axis - axis).norm() > projection_roundoff) {
            const double axis_norm = projected_axis.norm();
            if (!std::isfinite(axis_norm) ||
                axis_norm <=
                    std::sqrt(std::numeric_limits<double>::epsilon())) {
                curvature_requires_full_refit_ = true;
                return false;
            }
            axis = projected_axis / axis_norm;
        }
        const Eigen::VectorXd projected_transverse =
            physical * (physical.transpose() * transverse);
        if (!projected_transverse.allFinite() ||
            (projected_transverse - transverse).norm() >
                projection_roundoff * transverse.norm())
            transverse = projected_transverse;
    }
    transverse -= axis * axis.dot(transverse);
    const double transverse_norm = transverse.norm();
    curvature_requires_full_refit_ = true;
    if (!std::isfinite(transverse_norm) ||
        transverse_norm <= std::sqrt(std::numeric_limits<double>::epsilon()))
        return false;
    transverse /= transverse_norm;

    // Each stencil is a single budget decision. Only calls that reach the
    // potential count, including failed evaluations and excluding rows
    // promoted to training data below.
    const auto measure = [&](gpr::Observation& observation) {
        const auto rows = observation.R.rows();
        const auto before = getNumEvaluations();
        const bool ok = evaluateAccurateProbe(observation, potential);
        broadcastObservation(observation);
        last_certificate_probe_calls_ +=
            static_cast<std::size_t>(getNumEvaluations() - before);
        return ok && observation.G.rows() == rows &&
               observation.G.cols() == midpoint.R.cols() &&
               observation.E.rows() == rows && observation.E.cols() == 1 &&
               observation.G.allFinite() && observation.E.allFinite();
    };
    const double separation = std::max(dimer_sep, 1.0e-3);
    gpr::Observation plus, minus;
    plus.R = midpoint.R + separation * transverse.transpose();
    minus.R = midpoint.R - separation * transverse.transpose();
    // Every column of the index stencil has second-order truncation. A
    // forward axis action would contaminate the matrix's asymmetry with
    // first-order error and obscure resolved positive transverse modes.
    gpr::Observation axis_plus, axis_minus;
    axis_plus.R = midpoint.R + separation * axis.transpose();
    axis_minus.R = midpoint.R - separation * axis.transpose();
    const bool owned_axis_plus =
        image1.R.rows() == axis_plus.R.rows() &&
        image1.R.cols() == axis_plus.R.cols() &&
        dimerGeometriesCoincide(image1.R, axis_plus.R) &&
        image1.G.rows() == 1 && image1.G.cols() == midpoint.R.cols() &&
        image1.G.allFinite();
    if (!(std::isfinite(dimer_sep) && dimer_sep > 0.0)) return false;
    // Independent stencil positions share one oracle dispatch. An owned
    // axis endpoint remains an exact-position observation, without a new call.
    gpr::Observation probes;
    probes.R.resize(owned_axis_plus ? 3 : 4, midpoint.R.cols());
    probes.R.row(0) = plus.R;
    probes.R.row(1) = minus.R;
    if (!owned_axis_plus) probes.R.row(2) = axis_plus.R;
    probes.R.bottomRows(1) = axis_minus.R;
    if (!measure(probes)) return false;
    const auto copy_probe = [&](gpr::Observation& target, gpr::Index_t row) {
        target.resizeToMatch(probes, 1);
        target.copyRow(0, probes, row);
    };
    copy_probe(plus, 0);
    copy_probe(minus, 1);
    if (owned_axis_plus)
        axis_plus = image1;
    else
        copy_probe(axis_plus, 2);
    copy_probe(axis_minus, probes.R.rows() - 1);

    Eigen::MatrixXd basis(midpoint.R.cols(), 2);
    basis.col(0) = axis;
    basis.col(1) = transverse;
    Eigen::MatrixXd action(midpoint.R.cols(), 2);
    action.col(0) =
        (axis_plus.G - axis_minus.G).transpose() / (2.0 * separation);
    action.col(1) = (plus.G - minus.G).transpose() / (2.0 * separation);
    const auto ritzSpectrum = [&](const Eigen::MatrixXd& measured_action) {
        Eigen::Matrix2d ritz = basis.transpose() * measured_action;
        ritz = (0.5 * (ritz + ritz.transpose())).eval();
        return Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d>(ritz);
    };
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> spectrum =
        ritzSpectrum(action);
    if (spectrum.info() != Eigen::Success ||
        !spectrum.eigenvalues().allFinite())
        return false;
    log_man << "Second negative mode: measured subspace curvatures "
            << spectrum.eigenvalues().transpose() << " (surrogate second "
            << additional_gp_curvature_ << ").\n";

    // The Ritz vectors can mix the measured axes. Refine both columns and
    // carry their componentwise truncation and asymmetry into the matrix
    // bound; a stiff direction's error is not the weak eigenvalue's error.
    const Eigen::VectorXd even_residual =
        (0.5 * (plus.G + minus.G) - midpoint.G).row(0).transpose();
    const double anharmonic_scale = transverse.dot(even_residual) / separation;
    log_man << "Second negative mode: stencil anharmonicity scale "
            << anharmonic_scale << ".\n";
    bool refined_transverse = false;
    bool positive_transverse = false;
    double transverse_resolution = 0.0;
    Eigen::MatrixXd initial_truncation;
    // A screen, not a certificate: the even residual is the stencil's own
    // anharmonicity scale and does not bound the central-difference
    // truncation, which is the third derivative of the force
    // (curvatureResolvedByThirdDerivative). A coarse value below that scale
    // is refined here; one above it goes on to the measured complement and,
    // when a certificate is requested, to the complete stencil.
    if (!gpr::optim::curvatureResolvedByStencil(spectrum.eigenvalues()(1),
                                                anharmonic_scale)) {
        refined_transverse = true;
        Eigen::MatrixXd coarse = action;
        double fine_step = separation;
        bool resolved = false;
        for (int refinement = 0; refinement < 2 && !resolved; ++refinement) {
            fine_step *= 0.5;
            gpr::Observation fine_probes;
            fine_probes.R.resize(4, midpoint.R.cols());
            for (Eigen::Index column = 0; column < 2; ++column) {
                const Eigen::RowVectorXd offset =
                    fine_step * basis.col(column).transpose();
                fine_probes.R.row(2 * column) = midpoint.R.row(0) + offset;
                fine_probes.R.row(2 * column + 1) = midpoint.R.row(0) - offset;
            }
            if (!measure(fine_probes)) return false;
            Eigen::MatrixXd fine(midpoint.R.cols(), 2);
            for (Eigen::Index column = 0; column < 2; ++column)
                fine.col(column) = (fine_probes.G.row(2 * column) -
                                    fine_probes.G.row(2 * column + 1))
                                       .transpose() /
                                   (2.0 * fine_step);
            const auto refined = gpr::optim::analyzeRefinedMeasuredCurvature(
                basis, fine, coarse);
            if (!refined.valid) return false;
            initial_truncation = (coarse - fine) / 3.0;
            action = (4.0 * fine - coarse) / 3.0;
            spectrum = ritzSpectrum(action);
            if (spectrum.info() != Eigen::Success ||
                !spectrum.eigenvalues().allFinite())
                return false;
            transverse_resolution = gpr::optim::refinedCurvatureResolution(
                refined.resolution, anharmonic_scale);
            const auto sign = gpr::optim::refinedCurvatureSign(
                refined.curvatures(1), refined.resolution, anharmonic_scale);
            // Within the stencil's resolution of zero the mode is flat as far
            // as any affordable stencil can tell: index one at that
            // resolution, as the validation stencil reads a soft mode.
            positive_transverse =
                sign != gpr::optim::RefinedCurvatureSign::Negative;
            const bool negative_transverse =
                sign == gpr::optim::RefinedCurvatureSign::Negative &&
                refined.negative_pair_upper_bound < 0.0;
            resolved = positive_transverse || negative_transverse;
            log_man << "Second negative mode: refined Ritz curvatures "
                    << refined.curvatures.transpose() << " at separation "
                    << fine_step << ", resolution " << refined.resolution
                    << " (stencil " << transverse_resolution << ")"
                    << ", negative-pair upper bound "
                    << refined.negative_pair_upper_bound
                    << (sign == gpr::optim::RefinedCurvatureSign::Unresolved
                            ? ", unresolved: flat at this stencil"
                            : "")
                    << ".\n";
            coarse = std::move(fine);
        }
        // A second Ritz value that stays negative while the pair's bound
        // does not is no measured refusal of the midpoint.
        if (!resolved) positive_transverse = true;
    }

    // Two negative Ritz values suffice to reject an index-one candidate.
    // Without them the curvature model proposes further directions, and a
    // proposal counts only once it is measured.
    Eigen::MatrixXd unstable = basis * spectrum.eigenvectors();
    Eigen::VectorXd escape = unstable.col(1);
    // A curvature softer than the frequency resolution is flat: the force
    // tolerance does not locate a stationary point along it, and its sign
    // here is not its sign there.
    const auto flat_curvature = [&](const Eigen::VectorXd& cartesian) {
        return gpr::optim::curvatureAtWavenumber(
            index_frequency_resolution_, cartesian, atoms_config.atomic_masses);
    };
    if (positive_transverse ||
        !(spectrum.eigenvalues()(1) < -flat_curvature(escape))) {
        const Eigen::Index dimension = physical.cols();
        if (dimension < basis.cols()) return false;
        // A transported pair can lose a weak negative mode through coupling
        // to its complement. Its measured Ritz residuals propose at most one
        // extra direction per retained direction before the full stencil.
        // Only the complete stencil decides acceptance in this case.
        const Eigen::Index column_limit =
            complete_stencil_follows ? std::min(dimension, 2 * basis.cols())
                                     : dimension;
        // The verdict rests on measured columns. Two negative Ritz values
        // of the measured span are two negative curvatures of the Hessian
        // (Cauchy interlacing), so a refined negative pair refuses the
        // midpoint and supplies the escape. Part of a spectrum cannot
        // certify index one; the curvature model, completed with every
        // measured column, proposes where a second negative mode would be,
        // and that direction is measured before it counts. The midpoint is
        // terminal when the completed model has one negative curvature.
        // Sorted eigenvalues of a posterior over the unmeasured block carry
        // no sign: their lower edge is negative under any broad prior,
        // whatever the Hessian is (two columns of 75 gave -515 eV/A^2
        // against a measured +2.9 in the same span).
        // The model is the last certificate Hessian while the midpoint is
        // still the geometry that Hessian was built for, else the
        // surrogate spectrum at this midpoint.
        Eigen::MatrixXd curvature_prior;
        if (last_certificate_hessian_.rows() == midpoint.R.cols() &&
            last_certificate_hessian_.cols() == midpoint.R.cols() &&
            last_certificate_hessian_.allFinite() &&
            last_certificate_positions_.rows() == midpoint.R.rows() &&
            last_certificate_positions_.cols() == midpoint.R.cols() &&
            dimerGeometriesCoincide(last_certificate_positions_, midpoint.R)) {
            curvature_prior = last_certificate_hessian_;
        } else if (surrogate_spectrum_.valid &&
                   surrogate_spectrum_.R.rows() == midpoint.R.rows() &&
                   surrogate_spectrum_.R.cols() == midpoint.R.cols() &&
                   dimerGeometriesCoincide(surrogate_spectrum_.R, midpoint.R)) {
            curvature_prior = surrogate_spectrum_.modes *
                              surrogate_spectrum_.curvatures.asDiagonal() *
                              surrogate_spectrum_.modes.transpose();
        }
        Eigen::MatrixXd prior = Eigen::MatrixXd::Zero(dimension, dimension);
        if (curvature_prior.rows() == midpoint.R.cols())
            prior = physical.transpose() * curvature_prior * physical;
        if (auto* tracker = gpr::track::activeRun()) {
            gpr::track::JsonRecord record;
            record.add("oracle_calls", static_cast<long>(getNumEvaluations()))
                .add("positions",
                     Eigen::VectorXd(midpoint.R.row(0).transpose()))
                .add("physical_basis", physical)
                .add("measured_basis", basis)
                .add("measured_action", action)
                .add("curvature_prior", curvature_prior)
                .add("separation", separation);
            tracker->appendRecord("dimer/index_probe", record);
        }
        const Eigen::MatrixXd physical_sq = physical.array().square().matrix();
        const auto physical_variance =
            [&](const Eigen::VectorXd& cartesian_error) -> Eigen::VectorXd {
            return physical_sq.transpose() *
                   cartesian_error.array().square().matrix();
        };
        const double eps = std::numeric_limits<double>::epsilon();
        const double roundoff_scale =
            eps * std::max(action.norm(), midpoint.G.norm());
        // Roundoff of a central difference, entry by entry: the gradients'
        // magnitudes over the stencil width, above the actions' scale.
        const auto roundoff_error =
            [&](const Eigen::VectorXd& g_plus, const Eigen::VectorXd& g_minus,
                double step) -> std::optional<Eigen::VectorXd> {
            if (!(step > 0.0) || !std::isfinite(step) ||
                g_plus.size() != g_minus.size() || !g_plus.allFinite() ||
                !g_minus.allFinite())
                return std::nullopt;
            Eigen::VectorXd error =
                (eps * (g_plus.array().abs() + g_minus.array().abs()) /
                 (2.0 * step))
                    .max(roundoff_scale)
                    .matrix();
            if (!error.allFinite()) return std::nullopt;
            return error;
        };
        // Entrywise error of a coarse column: the even residual over the
        // separation, the stencil's own cubic scale, above roundoff.
        const auto coarse_error = [&](const Eigen::VectorXd& even_residual,
                                      const Eigen::VectorXd& roundoff)
            -> std::optional<Eigen::VectorXd> {
            if (!(separation > 0.0) || !std::isfinite(separation) ||
                even_residual.size() != roundoff.size() ||
                !even_residual.allFinite() || !roundoff.allFinite())
                return std::nullopt;
            Eigen::VectorXd error = (even_residual.array().abs() / separation)
                                        .max(roundoff.array())
                                        .matrix();
            if (!error.allFinite()) return std::nullopt;
            return error;
        };
        struct ColumnStencil {
            Eigen::VectorXd cartesian;
            Eigen::VectorXd coarse_action;
            Eigen::VectorXd even_residual;
            Eigen::VectorXd refined_action;
        };
        std::vector<gpr::optim::MeasuredHessianColumn> columns;
        std::vector<ColumnStencil> stencils;
        const Eigen::VectorXd axis_even =
            (0.5 * (axis_plus.G + axis_minus.G) - midpoint.G)
                .row(0)
                .transpose();
        for (Eigen::Index j = 0; j < 2; ++j) {
            const Eigen::VectorXd even = j == 0 ? axis_even : even_residual;
            const auto roundoff = roundoff_error(
                (j == 0 ? axis_plus.G : plus.G).row(0).transpose(),
                (j == 0 ? axis_minus.G : minus.G).row(0).transpose(),
                separation);
            if (!roundoff) return false;
            auto error = coarse_error(even, *roundoff);
            if (!error) return false;
            if (refined_transverse && initial_truncation.cols() == 2) {
                const Eigen::VectorXd column = initial_truncation.col(j);
                if (!column.allFinite()) return false;
                *error = column.array().abs().max(roundoff->array()).matrix();
            }
            columns.push_back({physical.transpose() * basis.col(j),
                               physical.transpose() * action.col(j),
                               physical_variance(*error), refined_transverse});
            stencils.push_back({basis.col(j), action.col(j), even, {}});
        }
        const auto measure_pair = [&](const Eigen::VectorXd& cartesian,
                                      double step, gpr::Observation& probes) {
            probes.R.resize(2, midpoint.R.cols());
            probes.R.row(0) = midpoint.R.row(0) + step * cartesian.transpose();
            probes.R.row(1) = midpoint.R.row(0) - step * cartesian.transpose();
            return measure(probes);
        };
        // A coarse column: two calls at the separation.
        const auto measure_column = [&](const Eigen::VectorXd& direction) {
            const Eigen::VectorXd cartesian = physical * direction;
            gpr::Observation probes;
            if (!measure_pair(cartesian, separation, probes)) return false;
            const Eigen::VectorXd coarse =
                (probes.G.row(0) - probes.G.row(1)).transpose() /
                (2.0 * separation);
            const Eigen::VectorXd even =
                (0.5 * (probes.G.row(0) + probes.G.row(1)) - midpoint.G.row(0))
                    .transpose();
            const auto roundoff =
                roundoff_error(probes.G.row(0).transpose(),
                               probes.G.row(1).transpose(), separation);
            if (!roundoff) return false;
            const auto error = coarse_error(even, *roundoff);
            if (!error) return false;
            log_man << "Measured dimer spectrum: column " << columns.size()
                    << " model curvature " << direction.dot(prior * direction)
                    << " measured "
                    << direction.dot(physical.transpose() * coarse) << ".\n";
            columns.push_back({direction, physical.transpose() * coarse,
                               physical_variance(*error), false});
            stencils.push_back({cartesian, coarse, even, {}});
            return true;
        };
        // The verdict on the midpoint: no measured second negative mode,
        // or an escape along a measured negative pair.
        enum class IndexVerdict { Undecided, IndexOne, Escape };
        IndexVerdict verdict = IndexVerdict::Undecided;
        gpr::optim::NegativeRitzPairRefinement negative_ritz_refinement;
        Eigen::MatrixXd measured_negative_pair;
        Eigen::VectorXd measured_lowest_mode;
        Eigen::MatrixXd completed;
        // A second Ritz value within the coarse resolution of zero has no
        // sign until its pair is refined; that is done once per verdict.
        bool verdict_pair_refined = false;
        while (verdict == IndexVerdict::Undecided) {
            const Eigen::Index measured_count =
                static_cast<Eigen::Index>(columns.size());
            Eigen::MatrixXd measured_basis(dimension, measured_count);
            Eigen::MatrixXd measured_action(dimension, measured_count);
            for (Eigen::Index j = 0; j < measured_count; ++j) {
                measured_basis.col(j) = columns[j].direction;
                measured_action.col(j) = columns[j].action;
            }
            const auto measured = gpr::optim::analyzeMeasuredCurvature(
                measured_basis, measured_action);
            if (!measured.valid) return false;
            // The lowest Ritz value bounds the lowest curvature from above,
            // so a span without a negative one does not refuse the
            // midpoint: the model's lowest mode is measured first, then
            // the Lanczos residuals below.
            const bool lowest_negative =
                measured.curvatures(0) < -measured.resolution;
            measured_lowest_mode = measured.modes.col(0);
            if (complete_stencil_follows && lowest_negative && measured_mode) {
                // The measured span supplies a rotation proposal even when
                // its complement still needs the complete index stencil.
                // The caller measures an endpoint along this proposal.
                *measured_mode = (physical * measured_lowest_mode).transpose();
                if (measured_mode->row(0).dot(orientation.row(0)) < 0.0)
                    *measured_mode *= -1.0;
            }
            // Two negative Ritz values reject index one once their refined
            // bound is negative. The coarse and fine actions use the same
            // two directions: mixing coarse columns does not preserve
            // their truncation terms. A rejected pair lowers the threshold
            // a later Ritz value must cross, so it is not measured twice.
            const Eigen::MatrixXd pair = physical * measured.modes.leftCols(2);
            // The coarse stencil's error bounds what a coarse Ritz value
            // can sign. A second value inside it is unresolved, and the
            // index-one verdict would rest on it: the pair is refined
            // first, as the independent validation refines its weak
            // modes.
            double coarse_pair_error = 0.0;
            {
                const Eigen::VectorXd coefficients =
                    measured_basis.transpose() * measured.modes.col(1);
                for (Eigen::Index j = 0; j < measured_count; ++j)
                    coarse_pair_error += coefficients(j) * coefficients(j) *
                                         columns[j].variance.sum();
                coarse_pair_error = std::sqrt(coarse_pair_error);
            }
            const bool second_unresolved =
                std::abs(measured.curvatures(1)) <=
                std::max(measured.resolution, coarse_pair_error);
            if (lowest_negative &&
                ((!verdict_pair_refined && second_unresolved) ||
                 measured.curvatures(1) <
                     std::min(negative_ritz_refinement.threshold,
                              -flat_curvature(pair.col(1))))) {
                verdict_pair_refined = true;
                gpr::optim::RefinedCurvatureActions refined_actions;
                gpr::Observation pair_rows;
                const auto refined = gpr::optim::refineMeasuredCurvature(
                    midpoint.R.row(0).transpose(), pair, separation,
                    [&](const Eigen::MatrixXd& positions) {
                        gpr::Observation probes;
                        probes.R.resize(positions.rows(), positions.cols());
                        probes.R = positions;
                        if (!measure(probes)) return Eigen::MatrixXd{};
                        pair_rows.append(probes);
                        return Eigen::MatrixXd(probes.G);
                    },
                    &refined_actions);
                if (!refined.valid) return false;
                log_man << "Second negative mode: refined measured Ritz "
                           "pair from "
                        << measured_count << " of " << dimension
                        << " directions, curvatures "
                        << refined.curvatures.transpose()
                        << ", negative-pair upper bound "
                        << refined.negative_pair_upper_bound << ".\n";
                if (refined.negative_pair_upper_bound <
                    -flat_curvature(refined.modes.col(1))) {
                    // The measured pair certifies index at this point.
                    // A cubic extrapolation can have no stationary root
                    // while a measured downhill escape remains possible.
                    // Its force target cannot veto that descent or replace
                    // the configured convergence criterion.
                    measured_negative_pair = refined.modes;
                    {
                        // The measured columns, completed by the scaled
                        // model, are the Hessian the order-one escape
                        // starts from.
                        const double scale =
                            gpr::optim::measuredCurvaturePriorScale(
                                prior, measured_basis, measured_action);
                        const Eigen::MatrixXd block =
                            gpr::optim::completeMeasuredHessian(
                                scale * prior, measured_basis, measured_action);
                        if (block.rows() == dimension)
                            escape_hessian_ =
                                physical * block * physical.transpose();
                    }
                    // The refit that follows the escape must see the
                    // measured negative curvature along the pair: a
                    // surrogate that never held these gradients places
                    // the weak mode positive and returns the dimer to
                    // the point it left. The pair's rows become training
                    // rows and stop counting as certificate calls.
                    if (pair_rows.R.rows() > 0 && pair_rows.G.allFinite()) {
                        retainStructuralObservation(pair_rows);
                        synchronizeObservedData();
                        last_certificate_probe_calls_ -= std::min(
                            last_certificate_probe_calls_,
                            static_cast<std::size_t>(pair_rows.R.rows()));
                    }
                    verdict = IndexVerdict::Escape;
                    break;
                }
                negative_ritz_refinement.rejected(measured, refined);
            }
            if (complete_stencil_follows && measured_count >= column_limit) {
                index_search_directions_ = pair;
                return true;
            }
            // The model keeps its own unmeasured block. Its scale is fitted
            // to the measured columns first: a model softer than the
            // measured actions, completed with them, has a spurious
            // negative Schur complement.
            const double model_scale = gpr::optim::measuredCurvaturePriorScale(
                prior, measured_basis, measured_action);
            completed = gpr::optim::completeMeasuredHessian(
                model_scale * prior, measured_basis, measured_action);
            const auto second = gpr::optim::completedSecondMode(
                completed, measured_basis, lowest_negative ? 1 : 0);
            const double second_flat =
                second.valid ? flat_curvature(physical * second.mode) : 0.0;
            const double completed_roundoff =
                std::numeric_limits<double>::epsilon() * dimension *
                completed.norm();
            const double completed_resolution =
                std::max(measured.resolution, completed_roundoff);
            log_man << "Measured dimer spectrum: " << measured_count
                    << " measured columns of " << dimension
                    << ", measured curvatures " << measured.curvatures(0) << " "
                    << measured.curvatures(1) << ", model scale " << model_scale
                    << ", model " << (lowest_negative ? "second" : "lowest")
                    << " curvature " << second.curvature << " (flat within "
                    << second_flat << "), certificate calls "
                    << last_certificate_probe_calls_ << ".\n";
            if (!complete_stencil_follows && second.valid &&
                second.curvature <
                    -std::max(completed_resolution, second_flat) &&
                second.unmeasured.size() == dimension) {
                if (!measure_column(second.unmeasured)) return false;
                continue;
            }
            // The model can miss a soft mode it never saw. The measured
            // span is then extended as a Lanczos iteration on the second
            // Ritz pair, and on the lowest pair while the span holds no
            // negative value: the larger residual H u - theta u, outside
            // the span, is the next column. A pair is converged when its
            // residual is within the stencil resolution of its Ritz value,
            // so an eigenvalue of the Hessian lies there (Bauer-Fike), and
            // a nonnegative second value is index one at that resolution.
            // Converging the lowest pair once it is negative is the
            // rotation's work; here it measures stiff directions only.
            if (measured_count < dimension) {
                Eigen::VectorXd next;
                double largest = 0.0;
                for (Eigen::Index k = lowest_negative ? 1 : 0; k < 2; ++k) {
                    const Eigen::VectorXd coefficients =
                        measured_basis.transpose() * measured.modes.col(k);
                    Eigen::VectorXd residual =
                        measured_action * coefficients -
                        measured.curvatures(k) * measured.modes.col(k);
                    const double residual_norm = residual.norm();
                    // The stencil error of each column, carried through
                    // the Ritz combination, bounds what a residual can
                    // resolve.
                    double stencil_variance = 0.0;
                    for (Eigen::Index j = 0; j < measured_count; ++j)
                        stencil_variance += coefficients(j) * coefficients(j) *
                                            columns[j].variance.sum();
                    // Below roundoff of the Ritz product a residual
                    // carries no direction.
                    const double roundoff =
                        64.0 * std::numeric_limits<double>::epsilon() *
                        static_cast<double>(dimension) * measured_action.norm();
                    const double tolerance = std::max(
                        {measured.resolution, std::sqrt(stencil_variance),
                         roundoff, flat_curvature(pair.col(k))});
                    for (int pass = 0; pass < 2; ++pass)
                        residual -=
                            measured_basis *
                            (measured_basis.transpose() * residual).eval();
                    log_man << "Measured dimer spectrum: Ritz pair " << k
                            << " residual " << residual_norm
                            << " against resolution " << tolerance << ".\n";
                    const double outside = residual.norm();
                    if (residual_norm > tolerance && outside > largest &&
                        outside >
                            std::sqrt(std::numeric_limits<double>::epsilon()) *
                                residual_norm) {
                        largest = outside;
                        next = residual / outside;
                    }
                }
                if (next.size() == dimension) {
                    if (!measure_column(next)) return false;
                    continue;
                }
            }
            if (complete_stencil_follows) {
                index_search_directions_ = pair;
                return true;
            }
            if (!lowest_negative) {
                log_man << "Measured dimer spectrum: lowest measured "
                           "curvature "
                        << measured.curvatures(0)
                        << " is not negative; no saddle here.\n";
                return false;
            }
            // A negative eigenvalue can lie outside a converged measured
            // span, and only measuring the complement settles it. While
            // the completed Hessian resolves a second negative eigenvalue,
            // the softest unmeasured direction of the completion is
            // measured next, until the span is complete or the completion
            // holds one negative eigenvalue. The completion proposes an
            // unmeasured direction even when its curvature falls within the
            // uncertainty of the measured block.
            if (completed.rows() == dimension && measured_count < dimension) {
                const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> whole(
                    completed, Eigen::EigenvaluesOnly);
                if (whole.info() == Eigen::Success &&
                    whole.eigenvalues()(1) <
                        -std::max(completed_roundoff, second_flat)) {
                    const Eigen::MatrixXd complement =
                        gpr::linalg::orthonormalComplement(measured_basis);
                    const Eigen::MatrixXd block =
                        complement.transpose() * completed * complement;
                    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> soft(
                        0.5 * (block + block.transpose()));
                    if (soft.info() == Eigen::Success) {
                        Eigen::VectorXd direction =
                            complement * soft.eigenvectors().col(0);
                        for (int pass = 0; pass < 2; ++pass)
                            direction -=
                                measured_basis *
                                (measured_basis.transpose() * direction).eval();
                        if (direction.norm() > 0.0) {
                            log_man
                                << "Measured dimer spectrum: the completion "
                                   "holds a second eigenvalue "
                                << whole.eigenvalues()(1)
                                << "; measuring its softest unmeasured "
                                   "direction.\n";
                            if (!measure_column(direction.normalized()))
                                return false;
                            continue;
                        }
                    }
                }
            }
            verdict = IndexVerdict::IndexOne;
        }
        if (completed.rows() == dimension) {
            last_certificate_hessian_ =
                physical * completed * physical.transpose();
            last_certificate_positions_ = midpoint.R;
        }
        if (verdict == IndexVerdict::IndexOne) {
            // Measured actions are stored for the rotor when they span its
            // constraint. Every proposed orientation still receives an
            // oracle endpoint.
            const Eigen::MatrixXd rotation_physical =
                std::isfinite(transition_param.rotrem_thresh)
                    ? gpr::optim::physicalCurvatureBasis(
                          midpoint.R, atoms_config, project_measured_rotations_,
                          gpr::optim::RigidMotionMetric::Cartesian)
                    : Eigen::MatrixXd::Identity(midpoint.R.cols(),
                                                midpoint.R.cols());
            Eigen::MatrixXd directions(midpoint.R.cols(), stencils.size());
            Eigen::MatrixXd actions(midpoint.R.cols(), stencils.size());
            for (std::size_t j = 0; j < stencils.size(); ++j) {
                directions.col(j) = stencils[j].cartesian;
                actions.col(j) = stencils[j].refined_action.size() > 0
                                     ? stencils[j].refined_action
                                     : stencils[j].coarse_action;
            }
            const Eigen::MatrixXd rotation_actions =
                gpr::optim::transportMeasuredHessianActions(
                    midpoint.R, midpoint.G, directions, actions,
                    rotation_physical,
                    !gpr::geometry::cellIsMicLattice(atoms_config.cell));
            if (rotation_actions.cols() == rotation_physical.cols() &&
                rotation_actions.rows() == midpoint.R.cols() &&
                rotation_actions.allFinite()) {
                measured_rotation_reference_ = midpoint;
                measured_rotation_separation_ = dimer_sep;
                measured_rotation_physical_ = rotation_physical;
                measured_rotation_basis_ = rotation_physical;
                measured_rotation_actions_ = rotation_actions;
            }
            if (measured_mode) {
                *measured_mode = (physical * measured_lowest_mode).transpose();
                if (measured_mode->row(0).dot(orientation.row(0)) < 0.0)
                    *measured_mode *= -1.0;
            }
            index_search_directions_.resize(0, 0);
            return true;
        }
        unstable = std::move(measured_negative_pair);
        escape = unstable.col(1);
    }

    index_search_directions_ = unstable;
    if (midpoint.G.row(0).dot(escape) < 0.0) escape = -escape;
    const double step = std::isfinite(transition_param.max_step_length) &&
                                transition_param.max_step_length > 0.0
                            ? transition_param.max_step_length
                            : separation;
    if (midpoint.E.size() == 0 || !std::isfinite(midpoint.E(0, 0)))
        return false;
    // The order-one session follows the surrogate after a full fit on the
    // measured curvature rows. Its endpoint is measured and retained for
    // ordinary posterior conditioning. A failed surrogate escape uses a
    // measured descent whose rows enter the same refit policy.
    if (escapeByOrderOneSaddleSession(midpoint, potential, recovery)) {
        log_man << "Second negative mode: measured the order-one surrogate "
                   "escape at "
                << (recovery.R - midpoint.R).norm()
                << " displacement for GP conditioning.\n";
        return false;
    }
    // Preserve unconsumed curvature. Active refits check every new descent
    // row; a policy using one witness requires a full fit of the escape.
    curvature_requires_full_refit_ = curvature_requires_full_refit_ ||
                                     !gpr_model->activePosteriorRefitsEnabled();
    // Negative curvature supplies an escape direction; the measured energy
    // sets its length. Halving finds the first downhill trial down to
    // separation*1e-3, the same floor as the higher-order restart, and the
    // displacement then doubles while the measured energy keeps falling.
    // A weak negative mode (a curvature of -0.03 eV/A^2 descends by 4e-5 eV
    // over 0.05 A) cannot be represented by a refit after one short step,
    // and the dimer climbs back to the point it left; walking the mode on
    // the true surface ends where its curvature has turned, and the retained
    // rows span the mode. An all-uphill search is not an escape.
    descendMeasuredNegativeMode(midpoint, escape, separation, step, potential,
                                recovery);
    return false;
}

bool AtomicDimer::descendMeasuredNegativeMode(const gpr::Observation& midpoint,
                                              const Eigen::VectorXd& escape,
                                              double separation, double step,
                                              pot::PotentialWrapper& potential,
                                              gpr::Observation& recovery)
{
    int rank = 0;
    int nprocs = 1;
    mpiWorld(rank, nprocs);
    separation = broadcastDouble(separation);
    step = broadcastDouble(step);
    // Rank zero owns the geometry and line-search decisions. Every rank
    // enters the same oracle collectives even when its local mode or
    // retraction would differ at roundoff.
    const auto propose = [&](double displacement, const gpr::Coord& previous,
                             gpr::Observation& observation) {
        bool retracted = true;
        if (rank == 0) {
            observation.R = midpoint.R + displacement * escape.transpose();
            gpr::LBFGSInfo step_info;
            // True curvature and measured energy own this step. The GP
            // radius controls surrogate proposals only.
            (void)limitTranslationGeometry(midpoint.R, step_info,
                                           observation.R);
            if (midpoint.R.cols() >= 6 &&
                !retractTranslationGeometry(midpoint.R, observation.R)) {
                observation.R = midpoint.R;
                retracted = false;
            } else {
                (void)limitTranslationGeometry(midpoint.R, step_info,
                                               observation.R);
            }
        }
        broadcastDenseMatrix(observation.R);
        return broadcastBool(retracted && observation.R.allFinite() &&
                             !dimerGeometriesCoincide(observation.R, previous));
    };
    const auto downhill = [](const gpr::Observation& observation,
                             const gpr::Observation& reference) {
        return broadcastBool(observation.E.size() > 0 &&
                             std::isfinite(observation.E(0, 0)) &&
                             observation.G.allFinite() &&
                             observation.E(0, 0) < reference.E(0, 0));
    };
    const auto measure_retained = [&](gpr::Observation& observation) {
        evaluateAccurateEnergyAndForce(observation, potential,
                                       /*apply_emd_dedup=*/false);
        broadcastObservation(observation);
        synchronizeObservedData();
    };
    bool escaped = false;
    last_escape_descent_calls_ = 0;
    for (double length = step; !escaped && length > separation * 1e-3;
         length *= 0.5) {
        bool distinct_trial = false;
        for (double sign: {-1.0, 1.0}) {
            gpr::Observation trial;
            if (!propose(sign * length, midpoint.R, trial)) continue;
            distinct_trial = true;
            measure_retained(trial);
            if (downhill(trial, midpoint)) {
                recovery = trial;
                escaped = true;
                for (double next = 2.0 * length;; next *= 2.0) {
                    gpr::Observation further;
                    if (!propose(sign * next, recovery.R, further)) break;
                    measure_retained(further);
                    ++last_escape_descent_calls_;
                    if (!downhill(further, recovery)) break;
                    recovery = further;
                }
                break;
            }
        }
        if (!distinct_trial) break;
    }
    if (!escaped) {
        recovery = midpoint;
        log_man << "Second negative mode: every measured trial was uphill; "
                   "no escape retained.\n";
        return false;
    }
    if (measured_trial_trust_ &&
        !dimerGeometriesCoincide(recovery.R, midpoint.R)) {
        // The measured displacement supplies a local spread for the full
        // refit at its new anchor. Subsequent GP proposals retain their
        // force-agreement acceptance and radius contraction.
        const double spread = (recovery.R - midpoint.R).norm();
        if (measured_trial_trust_->tau() * spread >
            measured_trial_trust_->radius())
            measured_trial_trust_->initFromTrainingSpread(spread);
        setMeasuredTrialAnchor(recovery.R);
    }
    log_man << "Second negative mode: retaining the measured escape at "
            << (recovery.R - midpoint.R).norm()
            << " displacement for a full GP refit.\n";
    return true;
}

rgsaddle_status_t AtomicDimer::orderOneSurface(
    void* user, gpr_rgsaddle_surface_request_t* request)
{
    auto* dimer = static_cast<AtomicDimer*>(user);
    if (dimer == nullptr || request == nullptr || request->n_images != 1)
        return RGSADDLE_NULL_SESSION;
    return gpr::neb::detail::evaluateSurface(
        request, [&](const auto& positions, gpr::Observation& point) {
            point.R = positions;
            dimer->calculateApproximatePotential(point);
            return RGSADDLE_OK;
        });
}

int AtomicDimer::orderOneHvp(void* user, int64_t n_dof, const double* position,
                             const double* vector, double* action)
{
    auto* dimer = static_cast<AtomicDimer*>(user);
    if (dimer == nullptr || dimer->gpr_model == nullptr)
        return RGSADDLE_NULL_SESSION;
    const auto start = std::chrono::steady_clock::now();
    int status = RGSADDLE_SURFACE_FAILED;
    {
        gpr::ScopedPredictTimer predict_timer;
        gpr::neb::GprRgsaddleUser ctx{dimer->gpr_model};
        // local_potential_reference_ is an affine energy/gradient anchor; its
        // second derivative is identically zero.
        status =
            gpr::neb::gprRgsaddleHvp(&ctx, n_dof, position, vector, action);
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    dimer->gp_predict_seconds_ += seconds;
    dimer->gp_predict_mean_seconds_ += seconds;
    ++dimer->gp_predict_calls_;
    ++dimer->gp_predict_mean_calls_;
    return status;
}

std::vector<std::uint8_t> AtomicDimer::movingAtomicElements(
    Eigen::Index n_atoms) const
{
    std::vector<std::uint8_t> elements;
    if (n_atoms <= 0) return elements;
    const Eigen::Index total = atoms_config.atomicNrs.size();
    if (total <= 0 || atoms_config.is_frozen.size() != total) return elements;
    elements.reserve(static_cast<std::size_t>(n_atoms));
    const auto* z_data = atoms_config.atomicNrs.data();
    const auto* frozen_data = atoms_config.is_frozen.data();
    for (Eigen::Index a = 0; a < total; ++a) {
        if (frozen_data[a] != MOVING_ATOM) continue;
        const int z = static_cast<int>(z_data[a]);
        if (z < 1 || z > 118) return {};
        elements.push_back(static_cast<std::uint8_t>(z));
    }
    if (static_cast<Eigen::Index>(elements.size()) != n_atoms) return {};
    return elements;
}

bool AtomicDimer::bindOrderOneSellaSession(
    gpr::neb::RgSellaSaddle& session, gpr::neb::RgsaddleClient& client,
    Eigen::Index n_atoms, const Eigen::VectorXd& start,
    const Eigen::VectorXd& masses, double force_tol,
    const Eigen::VectorXd* mode_seed, double curvature_seed)
{
    if (!client.hasSellaSaddle() || n_atoms < 1 ||
        start.size() != 3 * n_atoms || masses.size() != n_atoms ||
        !start.allFinite() || !masses.allFinite())
        return false;
    const int32_t gate = gpr::neb::rgsaddleForceGate(convergence_force_norm);
    bool bound = false;
    // Automatic redundant internals require a complete free-atom frame with
    // chemical atomic numbers; subsystems (frozen atoms) and single-atom
    // frames fall back to Cartesian Sella.
    // rgsaddle scales the internal trust radius by pes.n_int() (~3N..6N);
    // normalize cfg.delta so the initial total internal radius matches
    // Sella's ~0.048 internal step scale bounded by the GP measured trust.
    if (!is_subsystem(atoms_config) && n_atoms >= 2 &&
        client.hasSellaAutoInternal()) {
        const std::vector<std::uint8_t> elements =
            movingAtomicElements(n_atoms);
        if (static_cast<Eigen::Index>(elements.size()) == n_atoms) {
            rgsaddle_topology_config_t topology{};
            const rgsaddle_topology_config_t* topo_ptr =
                client.topologyConfigDefault(&topology) == RGSADDLE_OK
                    ? &topology
                    : nullptr;
            const double* cell_ptr =
                gpr::geometry::cellIsMicLattice(atoms_config.cell)
                    ? atoms_config.cell
                    : nullptr;
            const double trust_cap =
                measured_trial_trust_ &&
                        std::isfinite(measured_trial_trust_->radius()) &&
                        measured_trial_trust_->radius() > 0.0
                    ? 0.5 * measured_trial_trust_->radius()
                    : 0.048;
            const double step_cap =
                std::isfinite(transition_param.max_step_length) &&
                        transition_param.max_step_length > 0.0
                    ? std::min(0.048, transition_param.max_step_length)
                    : 0.048;
            const double target_delta =
                std::clamp(std::min(step_cap, trust_cap), 1.0e-3, 0.048);
            const double per_internal_delta =
                target_delta /
                std::max<double>(1.0, 4.0 * static_cast<double>(n_atoms));
            bound = session.bindAutoInternal(
                client, n_atoms, start.data(), masses.data(), elements.data(),
                force_tol, gate, /*order=*/1, cell_ptr, topo_ptr,
                /*fixed=*/nullptr, per_internal_delta);
            if (bound) {
                // RestrictedKind::MaxInternalStep (ABI ordinal 1) weights bond
                // stretches (A) and angle/dihedral bends (rad) consistently.
                (void)session.setRestricted(1);
            }
        }
    }
    if (!bound && !session.bind(client, n_atoms, start.data(), masses.data(),
                                force_tol, gate, /*order=*/1))
        return false;

    double seed_curvature = curvature_seed;
    const bool valid_mode_seed =
        mode_seed != nullptr && mode_seed->size() == start.size() &&
        mode_seed->allFinite() && mode_seed->norm() > 0.0;
    // Register orderOneHvp only when the GP backend provides an analytic
    // mean-Hessian contraction; stencil-only residual backends (e.g. SOAP/ACE
    // environment residuals) use the seeded curvature and TS-BFGS updates
    // rather than nested 4-point finite-difference probes inside Rayleigh-Ritz.
    if (gpr_model != nullptr && all_obs.R.rows() > 0 &&
        all_obs.R.cols() == start.size()) {
        gpr::Coord at_start(1, start.size());
        at_start.row(0) = start.transpose();
        if (gpr_model->hasAnalyticMeanHessianAt(at_start)) {
            Eigen::VectorXd probe_dir = Eigen::VectorXd::Zero(start.size());
            if (valid_mode_seed)
                probe_dir = mode_seed->normalized();
            else
                probe_dir(0) = 1.0;
            Eigen::VectorXd probe_hv;
            bool hvp_ready = false;
            try {
                hvp_ready = gpr_model->calculateMeanHessianVectorDispatched(
                                at_start, probe_dir, probe_hv) &&
                            probe_hv.size() == start.size() &&
                            probe_hv.allFinite();
            } catch (const std::exception&) {
                hvp_ready = false;
            }
            if (hvp_ready) {
                (void)session.setHvp(&AtomicDimer::orderOneHvp, this);
                if (valid_mode_seed && !std::isfinite(seed_curvature))
                    seed_curvature = probe_dir.dot(probe_hv);
            }
        }
    }

    if (valid_mode_seed && std::isfinite(seed_curvature) &&
        seed_curvature < 0.0) {
        const Eigen::VectorXd unit_mode = mode_seed->normalized();
        (void)session.seedMode(unit_mode.data(), seed_curvature);
    }
    return true;
}

gpr::neb::RgsaddleClient& AtomicDimer::saddleClient()
{
    if (!kappa_dimer_client_)
        kappa_dimer_client_ = std::make_unique<gpr::neb::RgsaddleClient>();
    return *kappa_dimer_client_;
}

bool AtomicDimer::escapeByOrderOneSaddleSession(
    const gpr::Observation& midpoint, pot::PotentialWrapper& potential,
    gpr::Observation& recovery)
{
    const Eigen::Index dof = midpoint.R.cols();
    if (midpoint.R.rows() != 1 || dof < 3 || dof % 3 != 0 ||
        !midpoint.R.allFinite() || !gpr_model)
        return false;
    auto& client = saddleClient();
    if (!client.hasSellaSaddle()) return false;
    const auto n_atoms = dof / 3;
    const Eigen::VectorXd masses =
        gpr::optim::movingAtomicMasses(atoms_config, n_atoms);
    // The surrogate carries the measured pair once it is refit on those
    // rows; the order-one search then runs on the surrogate, and only the
    // point it returns is measured.
    curvature_requires_full_refit_ = true;
    refitGPRModel(false, midpoint, gpr::Coord(), false);
    const Eigen::Map<const Eigen::VectorXd> start(midpoint.R.data(), dof);
    // The restricted-step partitioned RFO starts from the measured
    // Hessian and updates it by Bofill from the surrogate gradients.
    // Without that session or that Hessian the Sella order-one session
    // (automatic redundant internals with analytic GP HVP when available)
    // is used.
    const bool measured_hessian =
        client.hasIndex1() && escape_hessian_.rows() == dof &&
        escape_hessian_.cols() == dof && escape_hessian_.allFinite();
    gpr::neb::RgSellaSaddle fallback;
    std::unique_ptr<RgsaddleIndex1, decltype(&rgsaddle_index1_free)> index1(
        nullptr, &rgsaddle_index1_free);
    if (measured_hessian) {
        const Eigen::VectorXd coordinate_masses =
            gpr::optim::cartesianMasses(masses);
        // Row-major, as the C entry point reads it.
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
            hessian = 0.5 * (escape_hessian_ + escape_hessian_.transpose());
        gpr_rgsaddle_index1_config_t config{};
        config.version.major = GPR_RGSADDLE_ABI_MAJOR;
        config.update = RGSADDLE_HESS_BOFILL;
        config.mode = RGSADDLE_NICHOLS_INDEX1;
        config.trust_radius = std::isfinite(transition_param.max_step_length) &&
                                      transition_param.max_step_length > 0.0
                                  ? transition_param.max_step_length
                                  : 0.1;
        config.force_tol = stop_citeria_dimer.force;
        config.fd_dr = std::max(dimer_sep, 1.0e-3);
        index1.reset(client.index1Create(&config, n_atoms, start.data(),
                                         hessian.data(),
                                         coordinate_masses.data()));
    }
    if (index1 == nullptr &&
        !bindOrderOneSellaSession(fallback, client, n_atoms, start, masses,
                                  stop_citeria_dimer.force))
        return false;
    const auto session_step = [&](gpr_rgsaddle_report_t& out) {
        if (index1 != nullptr)
            return client.index1Step(index1.get(),
                                     &AtomicDimer::orderOneSurface, this,
                                     &out) == 0;
        return fallback.step(&AtomicDimer::orderOneSurface, this, out);
    };
    const auto session_position = [&](double* out) {
        if (index1 != nullptr)
            return client.index1Position(index1.get(), out) == 0;
        return fallback.position(out);
    };
    gpr_rgsaddle_report_t report{};
    // The surrogate is a model of the surface only near its training rows.
    // Each iterate is checked against the same interatomic-distance trust
    // test every surrogate translation of the dimer passes; the search
    // stops at the last iterate inside it, and that point is measured.
    // The number of physical directions bounds the iteration.
    gpr::Coord candidate(1, dof);
    Eigen::VectorXd accepted = start;
    for (Eigen::Index step = 0; step < dof; ++step) {
        if (!session_step(report) || !session_position(candidate.data()) ||
            !candidate.allFinite())
            break;
        gpr::Index_t outside = 0;
        if (isInterAtomicDistanceTooBig(candidate, all_obs.R, outside)) break;
        accepted = candidate.row(0).transpose();
        if (report.status == RGSADDLE_STATUS_CONVERGED ||
            report.max_force <= stop_citeria_dimer.force)
            break;
    }
    escape_hessian_.resize(0, 0);
    recovery.R.resize(1, dof);
    recovery.R.row(0) = accepted.transpose();
    if (dimerGeometriesCoincide(recovery.R, midpoint.R)) return false;
    evaluateAccurateEnergyAndForce(recovery, potential,
                                   /*apply_emd_dedup=*/false);
    broadcastObservation(recovery);
    synchronizeObservedData();
    return recovery.G.allFinite();
}

bool AtomicDimer::restartFromHigherOrderPoint(
    const Eigen::MatrixXd& cartesian_hessian, const Eigen::VectorXd& kick,
    const gpr::Observation& measured_rows, pot::PotentialWrapper& potential)
{
    const Eigen::VectorXd final_position = getFinalCoordOfMidPoint();
    const Eigen::Index dof = final_position.size();
    if (dof == 0 || cartesian_hessian.rows() != dof ||
        cartesian_hessian.cols() != dof || kick.size() != dof ||
        !cartesian_hessian.allFinite() || !(kick.norm() > 0.0) ||
        gpr_model == nullptr)
        return false;
    if (measured_rows.R.rows() > 0 && measured_rows.G.allFinite()) {
        // The rows carry absolute oracle energies; the training set is
        // referenced to the search's zero level.
        gpr::Observation rows = measured_rows;
        aux::ProblemSetUp problem_setup;
        problem_setup.cutOffEnergy(E_zero_level, rows.E);
        retainStructuralObservation(rows);
        synchronizeObservedData();
    }
    gpr::Observation midpoint;
    midpoint.R.resize(1, dof);
    midpoint.R.row(0) = final_position.transpose();
    curvature_requires_full_refit_ = true;
    refitGPRModel(false, midpoint, gpr::Coord(), false);
    const double separation = std::max(dimer_sep, 1.0e-3);
    const Eigen::VectorXd direction = kick.normalized();
    gpr::Observation plus_side, minus_side;
    plus_side.R = midpoint.R + separation * direction.transpose();
    minus_side.R = midpoint.R - separation * direction.transpose();
    calculateApproximatePotential(plus_side);
    calculateApproximatePotential(minus_side);
    gpr::Observation start = midpoint;
    start.R =
        plus_side.E(0, 0) <= minus_side.E(0, 0) ? plus_side.R : minus_side.R;
    escape_hessian_ = 0.5 * (cartesian_hessian + cartesian_hessian.transpose());
    gpr::Observation recovery;
    // The session refits again; the rows above are already retained.
    if (!escapeByOrderOneSaddleSession(start, potential, recovery) ||
        dimerGeometriesCoincide(recovery.R, midpoint.R)) {
        // A prefit consumes the curvature even when the surrogate stays at
        // the midpoint. Without active row checks, the escape needs a full fit.
        curvature_requires_full_refit_ =
            curvature_requires_full_refit_ ||
            !gpr_model->activePosteriorRefitsEnabled();
        // A surrogate that still places the mode positive pulls the
        // session back. The escape is then measured: halving finds the
        // first downhill trial along the mode, and the displacement
        // doubles while the measured energy keeps falling.
        gpr::Observation centre;
        centre.R = midpoint.R;
        evaluateAccurateEnergyAndForce(centre, potential,
                                       /*apply_emd_dedup=*/false);
        if (centre.E.size() == 0 || !std::isfinite(centre.E(0, 0)))
            return false;
        const double step = std::isfinite(transition_param.max_step_length) &&
                                    transition_param.max_step_length > 0.0
                                ? transition_param.max_step_length
                                : separation;
        const double sign_choice =
            plus_side.E(0, 0) <= minus_side.E(0, 0) ? 1.0 : -1.0;
        bool escaped = false;
        recovery = centre;
        // Halving stops once the trial coincides with the midpoint in the
        // stored coordinates.
        for (double length = step; !escaped; length *= 0.5) {
            bool resolved = false;
            for (double sign: {sign_choice, -sign_choice}) {
                gpr::Observation trial;
                trial.R = midpoint.R + sign * length * direction.transpose();
                if (gpr::optim::coordinatesCoincideAtRoundoff(trial.R,
                                                              midpoint.R))
                    continue;
                resolved = true;
                evaluateAccurateEnergyAndForce(trial, potential,
                                               /*apply_emd_dedup=*/false);
                if (trial.E.size() > 0 && trial.G.allFinite() &&
                    trial.E(0, 0) < centre.E(0, 0)) {
                    recovery = trial;
                    escaped = true;
                    for (double next = 2.0 * length;; next *= 2.0) {
                        gpr::Observation further;
                        further.R =
                            midpoint.R + sign * next * direction.transpose();
                        gpr::Index_t outside = 0;
                        if (isInterAtomicDistanceTooBig(further.R, all_obs.R,
                                                        outside))
                            break;
                        evaluateAccurateEnergyAndForce(
                            further, potential, /*apply_emd_dedup=*/false);
                        if (!(further.E.size() > 0 && further.G.allFinite() &&
                              further.E(0, 0) < recovery.E(0, 0)))
                            break;
                        recovery = further;
                    }
                    break;
                }
            }
            if (!resolved) break;
        }
        if (!escaped) return false;
        broadcastObservation(recovery);
        synchronizeObservedData();
    }
    middle_point_init = recovery;
    retainMeasuredNegativeSubspace(cartesian_hessian, recovery.R);
    if (getFinalOrientation().size() == dof)
        orient_init = getFinalOrientation();
    log_man << "Higher-order restart: complete stencil refused the "
               "converged midpoint; order-one search moved "
            << (recovery.R - midpoint.R).norm() << ".\n";
    return true;
}

Eigen::MatrixXd AtomicDimer::gpMeanHessianAtMidpoint()
{
    const Eigen::VectorXd origin = getFinalCoordOfMidPoint();
    const Eigen::Index dof = origin.size();
    if (dof < 6 || dof % 3 != 0 || gpr_model == nullptr || !origin.allFinite())
        return {};
    gpr::Coord R(1, dof);
    R.row(0) = origin.transpose();
    Eigen::MatrixXd hessian;
    if (!gpr_model->calculateMeanHessian(R, hessian)) return {};
    return 0.5 * (hessian + hessian.transpose());
}

bool AtomicDimer::refineSaddleFromMeasuredHessian(
    const Eigen::MatrixXd& cartesian_hessian, pot::PotentialWrapper& potential,
    double resolution)
{
    return refineSaddleFromMeasuredHessian(cartesian_hessian, potential,
                                           nullptr, resolution);
}

bool AtomicDimer::refineSaddleFromMeasuredHessian(
    const Eigen::MatrixXd& cartesian_hessian, pot::PotentialWrapper& potential,
    gpr::Observation* raw_candidate, double resolution, bool complete_stencil)
{
    if (raw_candidate != nullptr) *raw_candidate = gpr::Observation();
    last_refinement_reached_index_one_ = false;
    // A model curvature inside the resolution of the measurement that
    // seeded the model carries no sign of its own.
    const double unresolved =
        std::isfinite(resolution) && resolution > 0.0 ? resolution : 0.0;
    const Eigen::VectorXd origin = getFinalCoordOfMidPoint();
    const Eigen::Index dof = origin.size();
    if (dof < 6 || dof % 3 != 0 || cartesian_hessian.rows() != dof ||
        cartesian_hessian.cols() != dof || !cartesian_hessian.allFinite() ||
        gpr_model == nullptr)
        return false;
    const Eigen::VectorXd masses =
        gpr::optim::movingAtomicMasses(atoms_config, dof / 3);
    const Eigen::VectorXd root = gpr::optim::cartesianMassRoots(masses);
    const Eigen::VectorXd inverse_root = root.cwiseInverse();
    const auto vibrational = [&](const Eigen::VectorXd& positions) {
        gpr::Coord geometry(1, positions.size());
        geometry.row(0) = positions.transpose();
        return gpr::optim::massWeightedPhysicalCurvatureBasis(geometry,
                                                              atoms_config);
    };
    // The model lives on all 3N mass-weighted coordinates; each step
    // projects it onto the vibrational complement of rigid motion at the
    // current geometry, so the rotation a long walk accumulates against a
    // basis fixed at the start does not appear as a flat mode.
    Eigen::MatrixXd model =
        (0.5 * (cartesian_hessian + cartesian_hessian.transpose()))
            .cwiseProduct(inverse_root * inverse_root.transpose());
    if (secant_config_.seed_curvature) {
        const Eigen::MatrixXd inverse_mass_weight =
            inverse_root * inverse_root.transpose();
        const gpr::optim::SecantSeedStatus seeded =
            gpr::optim::seedHessianFromSecant(
                model, secant_hessian_, inverse_mass_weight,
                gpr::optim::SecantSeedSupport::WholeHessian);
        if (seeded != gpr::optim::SecantSeedStatus::Seeded)
            std::cout << "[secant-seed] measured walk keeps the surrogate "
                         "Hessian: "
                      << gpr::optim::secantSeedStatusName(seeded) << "\n";
    }
    // Probes stay out of the training set; every rank uses the root's
    // measurement, so every rank takes the same steps.
    const auto probe = [&](const Eigen::VectorXd& position,
                           gpr::Observation& out,
                           gpr::Observation* raw = nullptr) {
        if (oracleBudgetSpent()) return false;
        out = gpr::Observation();
        out.R.resize(1, dof);
        out.R.row(0) = position.transpose();
        const bool ok = evaluateAccurateProbe(out, potential, raw);
        broadcastObservation(out);
        if (raw != nullptr) broadcastObservation(*raw);
        return ok && out.E.size() == 1 && std::isfinite(out.E(0, 0)) &&
               out.G.rows() == 1 && out.G.cols() == dof && out.G.allFinite();
    };
    // The terminal midpoint holds a measured energy and gradient in the
    // same energy gauge as each probe. Keep that measurement at unchanged
    // geometry and use the root's row on every rank.
    gpr::Observation current = middle_point_final;
    gpr::Observation current_raw;
    broadcastObservation(current);
    const bool measured_origin =
        current.R.rows() == 1 && current.R.cols() == dof &&
        current.R.allFinite() &&
        (current.R.row(0).transpose().array() == origin.array()).all() &&
        current.E.size() == 1 && current.E.allFinite() &&
        current.G.rows() == 1 && current.G.cols() == dof &&
        current.G.allFinite();
    if (!measured_origin && !probe(origin, current)) return false;
    const double start_energy = current.E(0, 0);
    double force = forceNormForConvergence(current.R.row(0), current.G.row(0));
    const double tolerance = stop_citeria_dimer.force;
    const double limit = std::isfinite(transition_param.max_step_length) &&
                                 transition_param.max_step_length > 0.0
                             ? transition_param.max_step_length
                             : std::max(dimer_sep, 1.0e-3);
    // The Cartesian radius starts at the translation limit. A Cartesian
    // step longer than that along a torsion stretches the bonds of the
    // turning fragment at second order, which a quadratic model carried
    // along the walk does not predict; the measured energy then departs
    // from the model. The energy-model score contracts and restores the
    // radius under the scale-free trust-region thresholds. That stretch
    // is set by how far each atom of the fragment moves, not by how many
    // atoms move. On an inferred model the limit bounds the whole step.
    // For a Hessian measured on every coordinate it bounds the largest
    // atomic displacement of the step, so the radius may reach the
    // length at which the most displaced atom moves by the limit.
    //
    // That atomic bound is itself a trust region and follows the same
    // rule. A walk down a torsion of 30 cm^-1 covers ångströms for a few
    // hundredths of an eV; at the fixed bound it took 168 measured steps
    // with none refused. A step that sat on the bound, whose energy the
    // model predicted and whose measured gradient the model reproduced to
    // within the force tolerance, doubles the bound; a refused step halves
    // it back toward the limit. The gradient is the witness on a flat mode,
    // where the energy change is below its own resolution.
    const gpr::ScaleFreeTrustConfig trust_config;
    double radius = limit;
    double cap_scale = 1.0;
    int cap_expansions = 0;
    log_man << "Measured partitioned RFO from the stencil Hessian: " << dof
            << " coordinates, step limit " << limit << ", radius " << radius
            << ", start energy " << start_energy << ", force " << force
            << ", tolerance " << tolerance << ", saddle energy floor "
            << (std::isfinite(saddle_energy_floor_) && E_zero_level.size() > 0
                    ? saddle_energy_floor_ - E_zero_level(0, 0)
                    : std::numeric_limits<double>::quiet_NaN())
            << " (relative to the zero level).\n";
    bool converged = false;
    bool abandoned = false;
    bool collapsed = false;
    Eigen::Index steps = 0;
    Eigen::Index rejected = 0;
    Eigen::Index expansions = 0;
    Eigen::Index refreshes = 0;
    Eigen::Index pair_checks = 0;
    Eigen::Index searched_directions = 0;
    bool pair_refused = false;
    // The mass-weighted mode maximized at the last accepted step.
    Eigen::VectorXd followed;
    // A rejected step proved the model wrong at the current point; the
    // steering modes are measured there before the next proposal.
    bool refresh_due = false;
    bool measured_here = false;
    Eigen::VectorXd lowest;
    const auto bofill = [](Eigen::MatrixXd& hessian, const Eigen::VectorXd& s,
                           const Eigen::VectorXd& y) {
        (void)gpr::optim::SecantHessian::update(
            hessian, gpr::optim::SecantHessianMethod::Bofill, s, y);
    };
    // Frames in which the model is quadratic at the current point: Cartesian
    // displacements first, then the internal coordinates of a free molecule.
    // A torsion is straight in internal coordinates; in Cartesian ones a
    // step along it stretches the bonds of the turning fragment at second
    // order, and the model carried along keeps the directions the fragment
    // had. Each frame predicts every trial, and the one whose gradient comes
    // nearer to the trial's judges it and proposes the next step. The
    // internal one carries the model and the followed mode to an accepted
    // point unless the gradient there proves the Cartesian one
    // (gpr::optim::carryingFrame).
    std::array<double, 9> cell{};
    std::copy_n(atoms_config.cell, cell.size(), cell.begin());
    const std::vector<int> species(
        atoms_config.atomicNrs.data(),
        atoms_config.atomicNrs.data() + atoms_config.atomicNrs.size());
    std::vector<gpr::optim::QuadraticFrame> frames;
    std::size_t steering_frame = 0;
    Eigen::Index internal_steps = 0;
    // The walk is accelerated by the dimer's GP. A trial whose predicted
    // force the posterior resolves to the convergence tolerance takes the
    // posterior mean instead of the oracle; every other trial is measured,
    // and a measured trial joins the training set and conditions the
    // posterior at fixed hyperparameters, so the next trials near it are
    // resolved. A point the walk ends at, refreshes its modes at or
    // certifies is always measured first.
    bool current_from_surrogate = false;
    Eigen::Index surrogate_trials = 0;
    double walk_condition_seconds = 0.0;
    double walk_mean_seconds = 0.0;
    double walk_variance_seconds = 0.0;
    double walk_oracle_seconds = 0.0;
    const auto seconds_since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                             t)
            .count();
    };
    // Each measured trial conditions the posterior. Through an active
    // correction that is a refit of an active set growing with every row
    // (2.5 s a row on oxirane); folded into the background once, it is an
    // append to the factor.
    if (gpr_model != nullptr) synchronizeObservedData();
    const bool walk_uses_gp = gpr_model != nullptr && all_obs.R.rows() > 0 &&
                              (gpr_model->isDecomposedSuccessfully() ||
                               gpr_model->hasActivePosterior());
    if (walk_uses_gp)
        log_man << "Soft-mode walk conditioning path: "
                << gpr_model->conditioningPathSummary(all_obs.R.rows() + 1)
                << "\n";
    // The principled nugget follows the row count, so a factor that carries
    // it cannot be extended by a row and every walk row would refactor the
    // whole posterior. The walk conditions once at the fitted
    // hyperparameters, holds the nugget at that factor's value and appends
    // each measured row; the nugget follows the row count again at the
    // driver's next full fit.
    struct NuggetRelease {
        gpr::GaussianProcessRegression* model;
        ~NuggetRelease()
        {
            if (model != nullptr) model->releasePrincipledNugget();
        }
    } nugget_release{walk_uses_gp ? gpr_model : nullptr};
    if (walk_uses_gp) {
        const auto start = std::chrono::steady_clock::now();
        if (gpr_model->hasActivePosterior())
            gpr_model->foldActivePosterior(all_obs);
        else if (!gpr_model->isDecomposedSuccessfully() ||
                 hasUnconditionedObservations())
            gpr_model->updateModelWithFullData(all_obs);
        gpr_model->freezePrincipledNugget();
        walk_condition_seconds += seconds_since(start);
        log_man << "Soft-mode walk conditioning path after folding: "
                << gpr_model->conditioningPathSummary(all_obs.R.rows() + 1)
                << "\n";
    }
    // Anchor posterior-mean trials to the latest measured walk point so a
    // finite-noise GP energy offset does not inject spurious energy jumps
    // across oracle<->surrogate transitions.
    gpr::Observation last_measured = current;
    LocalPotentialReference local_reference;
    local_reference.measured = &last_measured;
    struct RestoreReference {
        LocalPotentialReference*& slot;
        LocalPotentialReference* previous;
        ~RestoreReference()
        {
            slot = previous;
        }
    } restore_reference{local_potential_reference_, local_potential_reference_};
    local_potential_reference_ = walk_uses_gp ? &local_reference : nullptr;
    const auto set_last_measured = [&](const gpr::Observation& measured) {
        last_measured = measured;
        local_reference.factor_epoch =
            std::numeric_limits<std::uint64_t>::max();
    };
    const auto condition_on = [&](const gpr::Observation& measured) {
        if (!walk_uses_gp) return;
        const auto start = std::chrono::steady_clock::now();
        retainStructuralObservation(measured);
        synchronizeObservedData();
        // A row past the training-set bound drops configurations, which
        // changes the whole factor: it is rebuilt once at the fitted
        // hyperparameters with the nugget held at the new row count, and
        // the following rows append to it.
        if (boundObservationsToTrajectory()) {
            synchronizeObservedData();
            gpr_model->releasePrincipledNugget();
            gpr_model->invalidateTrainingFactorCache();
            gpr_model->updateModelWithFullData(all_obs);
            gpr_model->freezePrincipledNugget();
        } else {
            refreshGPRModelFixedTheta();
        }
        walk_condition_seconds += seconds_since(start);
    };
    const auto measure_current = [&]() {
        if (!current_from_surrogate) return true;
        gpr::Observation measured;
        gpr::Observation measured_raw;
        if (!probe(current.R.row(0).transpose(), measured,
                   raw_candidate != nullptr ? &measured_raw : nullptr))
            return false;
        condition_on(measured);
        current = measured;
        set_last_measured(current);
        if (raw_candidate != nullptr) current_raw = std::move(measured_raw);
        force = forceNormForConvergence(current.R.row(0), current.G.row(0));
        current_from_surrogate = false;
        return true;
    };
    const auto surrogate_trial = [&](const Eigen::VectorXd& position,
                                     gpr::Observation& out) {
        if (!walk_uses_gp || gpr_model->failedOptim()) return false;
        gpr::Observation guess;
        guess.R.resize(1, dof);
        guess.R.row(0) = position.transpose();
        auto start = std::chrono::steady_clock::now();
        calculateApproximatePotential(guess);
        walk_mean_seconds += seconds_since(start);
        if (!guess.hasSurfaceShape(1, dof) || !guess.E.allFinite() ||
            !guess.G.allFinite())
            return false;
        variance_probe_scratch_.R = guess.R;
        start = std::chrono::steady_clock::now();
        calculateApproximateVariance(variance_probe_scratch_);
        walk_variance_seconds += seconds_since(start);
        if (variance_probe_scratch_.G.size() == 0) return false;
        const double force_variance = maxPredictiveForceVariance(
            variance_probe_scratch_.G, convergence_force_norm);
        if (!std::isfinite(force_variance) ||
            !(force_variance <= tolerance * tolerance))
            return false;
        out = std::move(guess);
        return true;
    };
    // Each trial is at most one oracle call, as each outer iteration of the
    // dimer is; the walk takes the dimer's outer-iteration limit and its
    // oracle budget.
    for (Eigen::Index trials = 0;
         gpr::iterationAllowedByLimit(trials, max_iter_new_pairs.outer) &&
         !oracleBudgetSpent();
         ++trials) {
        const Eigen::VectorXd x = current.R.row(0).transpose();
        const Eigen::MatrixXd basis = vibrational(x);
        const Eigen::Index n = basis.cols();
        if (n < 2) break;
        Eigen::VectorXd curvature;
        Eigen::MatrixXd modes;
        const auto spectrum_of = [&basis](const Eigen::MatrixXd& hessian,
                                          Eigen::VectorXd& values,
                                          Eigen::MatrixXd& vectors) {
            const Eigen::MatrixXd reduced = basis.transpose() * hessian * basis;
            const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
                0.5 * (reduced + reduced.transpose()));
            if (spectrum.info() != Eigen::Success) return false;
            values = spectrum.eigenvalues();
            vectors = spectrum.eigenvectors();
            // The sign of an eigenvector is the solver's choice; a step
            // along a mode with no gradient component takes it. The entry
            // of largest magnitude is made positive, so every rank and
            // every linear-algebra build walks the same side.
            for (Eigen::Index k = 0; k < vectors.cols(); ++k) {
                Eigen::Index pivot = 0;
                vectors.col(k).cwiseAbs().maxCoeff(&pivot);
                if (vectors(pivot, k) < 0.0) vectors.col(k) *= -1.0;
            }
            return true;
        };
        const auto resolve = [&]() {
            return spectrum_of(model, curvature, modes);
        };
        if (!resolve()) break;
        // The walk steers by its two lowest modes. Measuring the Hessian
        // action along each of them, one oracle call per mode at the dimer
        // separation, corrects the model along those directions. Every
        // further mode whose curvature lies inside the resolution of the
        // seeding measurement is measured too: a secant model carried over
        // a long descent holds the sign of such a mode by inference alone,
        // and an inferred index-one point costs a complete stencil.
        const auto refresh = [&]() {
            // Without a dimer separation there is no displacement to
            // measure a Hessian action at; the secant model stands.
            if (!(dimer_sep > 0.0)) {
                refresh_due = false;
                measured_here = true;
                return true;
            }
            std::vector<Eigen::Index> columns{0, 1};
            for (Eigen::Index k = 2; k < n; ++k)
                if (std::abs(curvature(k)) <= unresolved) columns.push_back(k);
            const Eigen::Index measured_count =
                static_cast<Eigen::Index>(columns.size());
            Eigen::MatrixXd measured_basis(dof, measured_count);
            Eigen::MatrixXd measured_actions(dof, measured_count);
            for (Eigen::Index j = 0; j < measured_count; ++j) {
                const Eigen::Index k = columns[static_cast<std::size_t>(j)];
                const Eigen::VectorXd mode = basis * modes.col(k);
                Eigen::VectorXd direction = mode.cwiseQuotient(root);
                const double norm = direction.norm();
                if (!(norm > 0.0) || !std::isfinite(norm)) return false;
                direction *= dimer_sep / norm;
                gpr::Observation action;
                if (!probe(x + direction, action)) return false;
                const Eigen::VectorXd s = direction.cwiseProduct(root);
                const Eigen::VectorXd y = (action.G.row(0) - current.G.row(0))
                                              .transpose()
                                              .cwiseQuotient(root);
                const double length = mode.dot(s);
                if (!y.allFinite() || !(length > 0.0) || !std::isfinite(length))
                    return false;
                measured_basis.col(j) = mode;
                measured_actions.col(j) = y / length;
            }
            // Fresh actions constrain their measured block and cross terms.
            // The unmeasured block retains its model curvature.
            Eigen::MatrixXd refreshed = gpr::optim::completeMeasuredHessian(
                model, measured_basis, measured_actions);
            if (refreshed.rows() != dof) return false;
            model = std::move(refreshed);
            refresh_due = false;
            measured_here = true;
            ++refreshes;
            if (!resolve()) return false;
            log_man << "Measured partitioned RFO: refreshed the model along "
                    << columns.size() << " modes after step " << steps
                    << "; curvatures now " << curvature(0) << " "
                    << curvature(1) << ".\n";
            return true;
        };
        // An index-one model with the measured force inside the tolerance
        // ends the refinement; the complete stencil then judges the point.
        const auto index_one_candidate = [&]() {
            return steps > 0 && curvature(0) < 0.0 && curvature(1) > 0.0 &&
                   force <= tolerance;
        };
        // The two lowest curvatures of a secant model carried over a long
        // descent are measured, not inferred, after a rejected step and
        // before the complete stencil is spent on an index-one point.
        if ((refresh_due || index_one_candidate()) && current_from_surrogate) {
            if (!measure_current()) break;
        }
        if ((refresh_due || index_one_candidate()) && !measured_here) {
            if (!refresh()) break;
        }
        lowest = basis * modes.col(0);
        if (index_one_candidate()) {
            // A walk seeded by a complete stencil ends at a complete
            // stencil, which signs a weak mode by a four-point difference
            // along it. The walk meets a zero of its second curvature
            // first, where a one-sided action cannot sign it. The same
            // four-point difference along the two steering modes costs
            // eight calls, and a second curvature it finds negative
            // beyond its truncation error keeps the walk going instead of
            // spending the stencil on a point the stencil would refuse.
            // The stencil signs every mode inside its resolution, not the
            // steering pair alone: a floppy molecule has several, and the
            // walk has ended on a positive pair while another weak mode was
            // negative, which the stencil then refused. Each further weak
            // mode of the model takes the same four-point difference, four
            // calls where the refused stencil takes two per coordinate.
            if (unresolved > 0.0 && dimer_sep > 0.0) {
                std::vector<Eigen::Index> checked{0, 1};
                for (Eigen::Index k = 2; k < n; ++k)
                    if (std::abs(curvature(k)) <= unresolved)
                        checked.push_back(k);
                const Eigen::Index checked_count =
                    static_cast<Eigen::Index>(checked.size());
                Eigen::MatrixXd steering(dof, checked_count);
                for (Eigen::Index j = 0; j < checked_count; ++j)
                    steering.col(j) =
                        basis * modes.col(checked[static_cast<std::size_t>(j)]);
                bool sampled = true;
                const auto sample = [&](const Eigen::MatrixXd& points) {
                    Eigen::MatrixXd rows(points.cols(), dof);
                    for (Eigen::Index j = 0; sampled && j < points.cols();
                         ++j) {
                        gpr::Observation at;
                        sampled = probe(points.col(j), at);
                        if (sampled) rows.row(j) = at.G.row(0);
                    }
                    return sampled ? rows : Eigen::MatrixXd();
                };
                const auto refined = gpr::optim::refineWeakModes(
                    x, masses, steering, dimer_sep, sample);
                if (!sampled) break;
                if (refined.valid &&
                    refined.curvatures.size() == checked_count &&
                    refined.action.allFinite()) {
                    // These modes are the model's, and the model is inexact:
                    // measured positive, they can still lie beside a
                    // negative mode. The model completed with their actions
                    // has a second mode that leans out of the block. Two
                    // gradients measure that part, and the search goes on
                    // until the model expects the second curvature to stand,
                    // or has spent an eighth of the calls of the complete
                    // stencil.
                    const auto action_along =
                        [&](const Eigen::VectorXd& mode) -> Eigen::VectorXd {
                        const Eigen::VectorXd direction =
                            mode.cwiseQuotient(root);
                        const double norm = direction.norm();
                        const Eigen::MatrixXd rows =
                            sample(gpr::optim::centralDifferencePoints(
                                x, dimer_sep, direction / norm));
                        if (rows.rows() != 2) return {};
                        return (rows.row(0) - rows.row(1))
                                   .transpose()
                                   .cwiseQuotient(root) *
                               (norm / (2.0 * dimer_sep));
                    };
                    const auto search = gpr::optim::searchSecondNegativeMode(
                        model, basis, steering, refined.action, refined.error,
                        n / 8, action_along);
                    if (!sampled) break;
                    searched_directions += search.measured;
                    Eigen::MatrixXd measured =
                        gpr::optim::completeMeasuredHessian(model, search.basis,
                                                            search.action);
                    if (measured.rows() == dof && measured.allFinite()) {
                        model = std::move(measured);
                        measured_here = true;
                        ++pair_checks;
                        if (!resolve()) break;
                        lowest = basis * modes.col(0);
                    }
                    log_man << "Measured partitioned RFO: four-point "
                               "curvatures of the steering pair after step "
                            << steps << " are " << refined.curvatures(0) << " "
                            << refined.curvatures(1) << " (error "
                            << refined.error << "; " << checked_count - 2
                            << " further weak mode(s)); with "
                            << search.measured
                            << " further direction(s) the second curvature is "
                            << search.second << " and the completed model's "
                            << search.predicted << "; "
                            << (search.negative
                                    ? "one beyond the first is negative, "
                                      "the walk continues.\n"
                                    : "none beyond the first is "
                                      "negative.\n");
                    if (search.negative) pair_refused = true;
                }
            }
            // The model now holds the measured actions of the pair with
            // their cross terms, and its second curvature can lie below
            // the curvature measured along the earlier direction. The
            // walk ends only when that model is still index one: a pair
            // measured positive along an inexact direction has ended the
            // walk where the complete stencil still found a negative
            // second mode.
            if (!pair_refused && index_one_candidate()) {
                converged = true;
                break;
            }
            pair_refused = false;
        }
        // The model splits into the part quadratic in a frame's coordinates
        // and the curvature those coordinates have under the gradient. The
        // split follows the model and the gradient of the current point.
        if (frames.empty()) {
            frames.emplace_back(x, root);
            if (auto chart =
                    gpr::optim::spanningInternalChart(x, species, cell, n))
                frames.emplace_back(std::move(chart), root);
        }
        Eigen::VectorXd weighted_gradient;
        std::vector<Eigen::MatrixXd> split(frames.size());
        const auto split_model = [&]() {
            weighted_gradient =
                current.G.row(0).transpose().cwiseQuotient(root);
            for (std::size_t k = 0; k < frames.size(); ++k)
                split[k] =
                    frames[k].coordinateHessian(model, weighted_gradient);
        };
        split_model();
        struct Proposal {
            gpr::optim::RestrictedPartitionedRfoStep step;
            /// Mass-weighted mode that the step maximizes.
            Eigen::VectorXd maximized;
            /// Cartesian geometry that the step reaches in its frame.
            Eigen::VectorXd positions;
            double radius = 0.0;
            double radius_cap = 0.0;
            Eigen::Index followed_index = 0;
            double followed_overlap = 1.0;
            /// Gradient along the two lowest modes of the frame.
            std::array<double, 2> mode_gradients{};
        };
        const auto propose = [&](std::size_t frame) -> std::optional<Proposal> {
            Eigen::VectorXd values = curvature;
            Eigen::MatrixXd vectors = modes;
            if (frames[frame].internal() &&
                (split[frame].rows() != dof ||
                 !spectrum_of(split[frame], values, vectors)))
                return std::nullopt;
            const Eigen::VectorXd projected =
                vectors.transpose() * (basis.transpose() * weighted_gradient);
            const Eigen::MatrixXd spectrum_modes = basis * vectors;
            // Mode following (Baker): the maximized mode is the eligible mode
            // closest to the mode maximized at the last accepted step, not
            // the lowest. Two negative modes of comparable curvature trade
            // places as they cross; maximizing whichever is lowest climbed
            // one direction and then the other, and on Grignard the walk
            // zigzagged across 5 to 6 A for 200 steps. When the lowest
            // curvature is negative, following a positive or much softer mode
            // (above half of it) while minimizing the lowest drives the walk
            // downhill off the ridge through the energy floor. The other
            // modes keep their ascending order.
            const auto selection = gpr::optim::selectFollowedMode(
                values, spectrum_modes, followed);
            Eigen::VectorXd step_curvature(n);
            Eigen::VectorXd step_gradient(n);
            Eigen::MatrixXd weighted_modes(dof, n);
            std::vector<Eigen::Index> order{selection.index};
            for (Eigen::Index k = 0; k < n; ++k)
                if (k != selection.index) order.push_back(k);
            for (Eigen::Index k = 0; k < n; ++k) {
                const Eigen::Index source = order[static_cast<std::size_t>(k)];
                step_curvature(k) = values(source);
                step_gradient(k) = projected(source);
                weighted_modes.col(k) = spectrum_modes.col(source);
            }
            const Eigen::MatrixXd cartesian_modes =
                (weighted_modes.array().colwise() / root.array()).matrix();
            Proposal out;
            out.followed_index = selection.index;
            out.followed_overlap = selection.overlap;
            out.mode_gradients = {projected(0), projected(1)};
            out.maximized = weighted_modes.col(0);
            // Both augmented partitions share a scaling chosen on the
            // Cartesian radius, retaining their stationarity equations when
            // the unrestricted step is too long.
            if (complete_stencil) {
                // One re-solve at the length where this direction's most
                // displaced atom meets the translation limit can concentrate
                // the step onto fewer atoms and move one of them past the
                // limit. The cap solves again until that atom stays inside
                // it.
                auto capped = gpr::optim::capCompleteStencilPartitionedRfo(
                    step_curvature, step_gradient, cartesian_modes, radius,
                    cap_scale * limit);
                out.step = std::move(capped.proposal);
                out.radius = capped.radius;
                out.radius_cap = capped.radius_cap;
            } else {
                out.step = gpr::optim::restrictedPartitionedRfoStep(
                    step_curvature, step_gradient, cartesian_modes, radius);
                out.radius = radius;
                out.radius_cap = limit;
            }
            if (!out.step.valid) return std::nullopt;
            out.positions =
                frames[frame].reach(weighted_modes * out.step.eigen_step);
            if (out.positions.size() != dof) return std::nullopt;
            return out;
        };
        // A frame without coordinates for its own step leaves it to the
        // Cartesian one.
        if (steering_frame >= frames.size()) steering_frame = 0;
        std::optional<Proposal> proposal = propose(steering_frame);
        if (!proposal && steering_frame > 0) {
            steering_frame = 0;
            proposal = propose(steering_frame);
        }
        if (!proposal) break;
        radius = proposal->radius;
        const bool clamped = proposal->step.boundary;
        const double step_length = proposal->step.cartesian_step.norm();
        // Work at the requested force accuracy sets the model-error
        // allowance of the energy score. The dual displacement norm bounds
        // that work when the error of every atom lines up with its step;
        // summed over the atoms of a molecule it grows with their number
        // and, on a long step, absorbs a model that predicts the wrong sign
        // of the energy change, so the walk accepted and widened steps whose
        // force rose fortyfold. Errors of independent atoms add in
        // quadrature: the allowance is the tolerance times the Euclidean
        // length of the step.
        const double energy_floor = tolerance * step_length;
        /// A trial against the frame that predicted it best.
        struct Verdict {
            std::size_t frame = 0;
            /// The frame that carries the model there.
            std::size_t carrier = 0;
            /// What each frame expected there; not valid for a frame without
            /// coordinates for the trial.
            std::vector<gpr::optim::QuadraticFrame::Prediction> predicted;
            double measured_energy_change = 0.0;
            double agreement = 0.0;
            /// Defect of the modelled gradient at the trial against the
            /// measured one in the configured norm: on a flat mode it
            /// resolves the model where the energy cannot.
            double gradient_defect = 0.0;
            double ratio = 0.0;
            bool accepted = false;
        };
        const auto judge =
            [&](const gpr::Observation& at) -> std::optional<Verdict> {
            Verdict nearest;
            nearest.predicted.resize(frames.size());
            bool judged = false;
            for (std::size_t k = 0; k < frames.size(); ++k) {
                if (split[k].rows() != dof) continue;
                nearest.predicted[k] = frames[k].predict(
                    split[k], weighted_gradient, at.R.row(0).transpose());
                if (!nearest.predicted[k].valid) continue;
                const Eigen::RowVectorXd missed =
                    at.G.row(0) - nearest.predicted[k]
                                      .gradient.cwiseProduct(root)
                                      .transpose();
                if (!missed.allFinite()) continue;
                const double defect =
                    forceNormForConvergence(at.R.row(0), missed);
                if (judged && !(defect < nearest.gradient_defect)) continue;
                nearest.frame = k;
                nearest.gradient_defect = defect;
                judged = true;
            }
            if (!judged) return std::nullopt;
            const auto& expected = nearest.predicted[nearest.frame];
            const Eigen::RowVectorXd carried =
                expected.carried_gradient.cwiseProduct(root).transpose();
            nearest.agreement = gpr::optim::gradientChangeAgreement(
                at.G.row(0) - carried,
                expected.gradient.cwiseProduct(root).transpose() - carried);
            // The score compares the measured and the modelled energy change
            // over the clamped step. It is the two-sided defect of the model
            // beyond the allowance, relative to the predicted change; a
            // signed ratio of the changes would accept a step whose maximized
            // mode fell while the transverse modes fell further.
            nearest.measured_energy_change = at.E(0, 0) - current.E(0, 0);
            const double predicted = expected.energy_change;
            const double defect = std::max(
                0.0, std::abs(nearest.measured_energy_change - predicted) -
                         energy_floor);
            nearest.ratio = defect == 0.0 ? 1.0
                            : std::abs(predicted) > 0.0
                                ? 1.0 - defect / std::abs(predicted)
                                : 0.0;
            nearest.accepted = nearest.ratio >= trust_config.rho_shrink;
            nearest.carrier = gpr::optim::carryingFrame(
                frames, nearest.predicted,
                at.G.row(0).transpose().cwiseQuotient(root));
            return nearest;
        };
        gpr::Observation trial;
        gpr::Observation trial_raw;
        std::optional<Verdict> verdict;
        bool trial_from_surrogate = surrogate_trial(proposal->positions, trial);
        // A trial from the posterior that the walk's quadratic does not
        // reproduce is measured, not rejected: a refusal there contracts the
        // radius on the disagreement of two surrogates, and repeated, it
        // collapses the walk (Grignard: 43 refusals, then a third stencil).
        if (trial_from_surrogate) {
            verdict = judge(trial);
            trial_from_surrogate = verdict && verdict->accepted;
        }
        if (trial_from_surrogate) {
            ++surrogate_trials;
        } else {
            const auto oracle_start = std::chrono::steady_clock::now();
            if (!probe(proposal->positions, trial,
                       raw_candidate != nullptr ? &trial_raw : nullptr))
                break;
            walk_oracle_seconds += seconds_since(oracle_start);
            condition_on(trial);
            verdict = judge(trial);
        }
        if (!verdict) break;
        const double next =
            forceNormForConvergence(trial.R.row(0), trial.G.row(0));
        // A measured trial compared against an unmeasured surrogate origin
        // can fail the trust ratio on residual surrogate drift alone.
        // Rejecting would measure current before the refresh anyway, so
        // measure current first and judge the step on measured endpoints.
        if (!verdict->accepted && current_from_surrogate &&
            !trial_from_surrogate) {
            if (!measure_current()) break;
            split_model();
            verdict = judge(trial);
            if (!verdict) break;
        }
        const auto coordinates = [&](std::size_t k) {
            return frames[k].internal() ? "internal" : "Cartesian";
        };
        log_man << "Measured partitioned RFO step " << trials + 1
                << ": accepted " << steps << ", |x-x0| "
                << (trial.R.row(0).transpose() - origin).norm() << ", dE "
                << trial.E(0, 0) - start_energy << " (step measured "
                << verdict->measured_energy_change << ", model "
                << verdict->predicted[verdict->frame].energy_change
                << "), force " << next << ", curvatures " << curvature(0) << " "
                << curvature(1) << ", followed mode "
                << proposal->followed_index << " (overlap "
                << proposal->followed_overlap << ")"
                << ", mode gradients " << proposal->mode_gradients[0] << " "
                << proposal->mode_gradients[1] << ", step " << step_length
                << " of radius " << radius << ", RFO scaling "
                << proposal->step.scaling << ", hard case "
                << proposal->step.hard_case << ", agreement "
                << verdict->agreement << ", gradient defect "
                << verdict->gradient_defect << ", ratio " << verdict->ratio
                << (verdict->accepted ? ", accepted" : ", rejected")
                << ", proposed in " << coordinates(steering_frame)
                << ", judged in " << coordinates(verdict->frame)
                << (verdict->accepted ? ", carried in " : "")
                << (verdict->accepted ? coordinates(verdict->carrier) : "")
                << " coordinates\n";
        if (frames[steering_frame].internal()) ++internal_steps;
        steering_frame = verdict->frame;
        if (!verdict->accepted) {
            radius *= trust_config.shrink_factor;
            cap_scale = std::max(1.0, cap_scale * trust_config.shrink_factor);
            ++rejected;
            refresh_due = true;
            // A trial the stored coordinates cannot tell from the current
            // point ends the walk: the radius is below coordinate
            // resolution.
            if (gpr::optim::coordinatesCoincideAtRoundoff(trial.R, current.R)) {
                log_man << "Measured partitioned RFO: the radius collapsed "
                           "to coordinate resolution after "
                        << rejected << " rejected steps; the walk ends.\n";
                collapsed = true;
                break;
            }
            continue;
        }
        // A first-order saddle between the endpoints lies above both.
        // A trial below the floor leaves the saddle region only when its
        // measured energy agrees with the model; inaccurate trials contract
        // the radius without moving the accepted point.
        if (std::isfinite(saddle_energy_floor_) && E_zero_level.size() > 0 &&
            trial.E(0, 0) + E_zero_level(0, 0) < saddle_energy_floor_) {
            log_man << "Measured partitioned RFO: step " << steps + 1
                    << " measured " << trial.E(0, 0) + E_zero_level(0, 0)
                    << " eV, below the saddle energy floor "
                    << saddle_energy_floor_ << " eV; abandoning the walk.\n";
            abandoned = true;
            break;
        }
        // A clamped step the model predicted well restores the radius up
        // to the bound of this walk: the translation limit, or the length
        // at which the most displaced atom moves by it.
        if (clamped && verdict->ratio > trust_config.rho_grow) {
            const double next_radius = std::min(
                proposal->radius_cap, trust_config.grow_factor * radius);
            // Treat a radius already within rounding of radius_cap as on the
            // atomic bound so a 1-ULP upward jitter in the recomputed cap does
            // not burn an extra oracle step before growing cap_scale.
            constexpr double kRadiusBoundTolerance = 1.0e-12;
            if (next_radius > radius * (1.0 + kRadiusBoundTolerance)) {
                radius = next_radius;
                ++expansions;
            } else if (complete_stencil &&
                       std::isfinite(verdict->gradient_defect) &&
                       verdict->gradient_defect <= tolerance) {
                // On the atomic bound with a model that reproduced the
                // measured gradient: the bound grows for the next step.
                cap_scale *= trust_config.grow_factor;
                radius *= trust_config.grow_factor;
                ++cap_expansions;
            }
        }
        const std::size_t carrier = verdict->carrier;
        const Eigen::VectorXd arrived =
            trial.G.row(0).transpose().cwiseQuotient(root);
        followed = frames[carrier].carryDirection(proposal->maximized,
                                                  verdict->predicted[carrier]);
        Eigen::MatrixXd carried = frames[carrier].carryHessian(
            split[carrier], verdict->predicted[carrier], arrived, bofill);
        if (carried.rows() != dof || !carried.allFinite())
            carried = frames.front().carryHessian(
                split.front(), verdict->predicted.front(), arrived, bofill);
        model = std::move(carried);
        frames.clear();
        current = trial;
        if (!trial_from_surrogate) set_last_measured(current);
        if (raw_candidate != nullptr && !trial_from_surrogate)
            current_raw = std::move(trial_raw);
        current_from_surrogate = trial_from_surrogate;
        force = next;
        measured_here = false;
        ++steps;
    }
    // A walk that left the saddle region, or made no step, leaves the
    // refused midpoint to the order-one restart. Every other end hands
    // its end point, measured, to the next search.
    if (steps == 0 || abandoned) return false;
    if (current_from_surrogate && !measure_current()) return false;
    last_refinement_reached_index_one_ = converged;
    // With a model every measured trial, and the end point measured above,
    // already joined the training set through condition_on; retaining it
    // again would add a duplicate row.
    if (!walk_uses_gp) retainStructuralObservation(current);
    synchronizeObservedData();
    curvature_requires_full_refit_ = true;
    middle_point_init = current;
    if (raw_candidate != nullptr && converged && force < tolerance)
        *raw_candidate = std::move(current_raw);
    if (lowest.size() == dof && lowest.norm() > 0.0) {
        orient_init.resize(1, dof);
        orient_init.row(0) =
            lowest.cwiseQuotient(root).normalized().transpose();
    } else if (getFinalOrientation().size() == dof) {
        orient_init = getFinalOrientation();
    }
    log_man << "Soft second negative mode: measured partitioned RFO from the "
               "stencil Hessian took "
            << steps << " steps (" << surrogate_trials
            << " trials from the posterior; trial oracle "
            << walk_oracle_seconds << " s, conditioning "
            << walk_condition_seconds << " s, posterior mean "
            << walk_mean_seconds << " s, variance " << walk_variance_seconds
            << " s; " << rejected << " rejected, " << expansions
            << " radius expansions, " << cap_expansions
            << " atomic bound expansions, " << refreshes
            << " measured mode refreshes, " << pair_checks
            << " four-point pair checks with " << searched_directions
            << " further directions, " << internal_steps
            << " trials in internal coordinates), moved "
            << (current.R.row(0).transpose() - origin).norm()
            << ", energy change " << current.E(0, 0) - start_energy
            << ", force " << force
            << (converged ? ", index-one model."
                : collapsed
                    ? ", radius collapsed; the search continues from here."
                    : ", index one not reached.")
            << "\n";
    return true;
}

bool AtomicDimer::commitExternallyCertifiedRefinement(
    const gpr::Observation& raw_center,
    const Eigen::MatrixXd& certified_cartesian_hessian,
    const Eigen::MatrixXd& certified_mass_weighted_basis,
    bool first_order_certificate)
{
    gpr::Observation relative_center;
    gpr::Coord orientation;
    Eigen::MatrixXd symmetric;
    double curvature = std::numeric_limits<double>::quiet_NaN();
    double resolution = std::numeric_limits<double>::infinity();
    const auto prepare = [&]() {
        const Eigen::Index dimension = raw_center.R.cols();
        const Eigen::Index physical_dimension =
            certified_mass_weighted_basis.cols();
        if (!external_terminal_certificate_ || !first_order_certificate ||
            !last_refinement_reached_index_one_ || gpr_model == nullptr ||
            !curvature_requires_full_refit_ ||
            hasOptimizedCurrentObservedData() || dimension < 6 ||
            dimension % 3 != 0 || raw_center.R.rows() != 1 ||
            !raw_center.R.allFinite() || raw_center.E.rows() != 1 ||
            raw_center.E.cols() != 1 || !raw_center.E.allFinite() ||
            raw_center.G.rows() != 1 || raw_center.G.cols() != dimension ||
            !raw_center.G.allFinite() || E_zero_level.rows() != 1 ||
            E_zero_level.cols() != 1 || !E_zero_level.allFinite() ||
            middle_point_init.R.rows() != 1 ||
            middle_point_init.R.cols() != dimension ||
            middle_point_init.E.rows() != 1 ||
            middle_point_init.E.cols() != 1 ||
            middle_point_init.G.rows() != 1 ||
            middle_point_init.G.cols() != dimension ||
            !(raw_center.R.array() == middle_point_init.R.array()).all() ||
            !(raw_center.G.array() == middle_point_init.G.array()).all() ||
            certified_cartesian_hessian.rows() != dimension ||
            certified_cartesian_hessian.cols() != dimension ||
            !certified_cartesian_hessian.allFinite() ||
            certified_mass_weighted_basis.rows() != dimension ||
            physical_dimension < 2 || physical_dimension > dimension ||
            !certified_mass_weighted_basis.allFinite())
            return false;

        relative_center = raw_center;
        aux::ProblemSetUp setup;
        setup.cutOffEnergy(E_zero_level, relative_center.E);
        if (!relative_center.E.allFinite() ||
            !std::isfinite(relative_center.E(0, 0) + E_zero_level(0, 0)) ||
            relative_center.E(0, 0) + E_zero_level(0, 0) !=
                raw_center.E(0, 0) ||
            !(relative_center.E.array() == middle_point_init.E.array()).all() ||
            !(forceNormForConvergence(relative_center) <
              stop_citeria_dimer.force) ||
            (std::isfinite(saddle_energy_floor_) &&
             raw_center.E(0, 0) < saddle_energy_floor_) ||
            (std::isfinite(measured_energy_ceiling_) &&
             raw_center.E(0, 0) > measured_energy_ceiling_))
            return false;

        Eigen::VectorXd masses;
        try {
            masses =
                gpr::optim::movingAtomicMasses(atoms_config, dimension / 3);
        } catch (const std::invalid_argument&) {
            return false;
        }
        Eigen::MatrixXd cartesian_basis = certified_mass_weighted_basis;
        for (Eigen::Index atom = 0; atom < masses.size(); ++atom)
            cartesian_basis.middleRows(3 * atom, 3) /= std::sqrt(masses(atom));
        if (!cartesian_basis.allFinite()) return false;
        const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> frame_qr(
            certified_mass_weighted_basis);
        if (frame_qr.rank() != physical_dimension) return false;
        const Eigen::MatrixXd gram = certified_mass_weighted_basis.transpose() *
                                     certified_mass_weighted_basis;
        if (!gram.allFinite()) return false;
        const Eigen::LLT<Eigen::MatrixXd> gram_factor(gram);
        if (gram_factor.info() != Eigen::Success) return false;
        symmetric = 0.5 * certified_cartesian_hessian +
                    0.5 * certified_cartesian_hessian.transpose();
        const Eigen::MatrixXd reduced =
            cartesian_basis.transpose() * symmetric * cartesian_basis;
        if (!reduced.allFinite()) return false;
        // The supplied chart spans the certifier's complete physical space.
        // Its mass-weighted Gram matrix keeps the selected mode independent
        // of normalization and mixing of the supplied chart columns.
        const Eigen::MatrixXd sym_reduced =
            0.5 * (reduced + reduced.transpose());
        const Eigen::MatrixXd sym_gram = 0.5 * (gram + gram.transpose());
        const Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd>
            spectrum(sym_reduced, sym_gram);
        if (spectrum.info() != Eigen::Success ||
            !spectrum.eigenvalues().allFinite())
            return false;
        Eigen::VectorXd lam_sub = spectrum.eigenvalues().head(2);
        Eigen::MatrixXd x_sub = spectrum.eigenvectors().leftCols(2);
        if constexpr (gpr::safemath::hasRgsafemath()) {
            try {
                Eigen::VectorXd lam_refined = lam_sub;
                Eigen::MatrixXd x_refined = x_sub;
                (void)gpr::safemath::symGevSubsetRefine(
                    sym_reduced, sym_gram, x_refined, lam_refined, 4, 1e-13);
                if (lam_refined.allFinite() && x_refined.allFinite()) {
                    if (lam_refined(0) > lam_refined(1)) {
                        std::swap(lam_refined(0), lam_refined(1));
                        x_refined.col(0).swap(x_refined.col(1));
                    }
                    lam_sub = std::move(lam_refined);
                    x_sub = std::move(x_refined);
                }
            } catch (const std::exception&) {
                // Keep Eigen's verified GEV eigenpairs on refinement failure.
            }
        }
        Eigen::MatrixXd physical =
            frame_qr.householderQ() *
            Eigen::MatrixXd::Identity(dimension, physical_dimension);
        for (Eigen::Index atom = 0; atom < masses.size(); ++atom)
            physical.middleRows(3 * atom, 3) /= std::sqrt(masses(atom));
        const Eigen::MatrixXd measured =
            physical.transpose() * certified_cartesian_hessian * physical;
        if (!measured.allFinite()) return false;
        const Eigen::MatrixXd skew = 0.5 * (measured - measured.transpose());
        const Eigen::JacobiSVD<Eigen::MatrixXd> error_spectrum(skew);
        if (!error_spectrum.singularValues().allFinite()) return false;
        const double max_abs_eig =
            std::max(spectrum.eigenvalues().cwiseAbs().maxCoeff(),
                     lam_sub.cwiseAbs().maxCoeff());
        const double weighted_resolution =
            std::max(error_spectrum.singularValues().maxCoeff(),
                     std::numeric_limits<double>::epsilon() *
                         static_cast<double>(physical_dimension) * max_abs_eig);
        if (!(lam_sub(0) < -weighted_resolution) ||
            !(lam_sub(1) > weighted_resolution))
            return false;
        Eigen::VectorXd mode = cartesian_basis * x_sub.col(0);
        const double norm = gpr::safemath::blueNorm2(mode);
        if (!(norm > 0.0) || !std::isfinite(norm)) return false;
        mode /= norm;
        if (orient_init.rows() == 1 && orient_init.cols() == dimension &&
            orient_init.allFinite() && orient_init.row(0).dot(mode) < 0.0)
            mode = -mode;
        curvature = mode.dot(symmetric * mode);
        resolution = masses.maxCoeff() * weighted_resolution;
        if (!mode.allFinite() || !std::isfinite(curvature) ||
            !std::isfinite(resolution) || !(curvature < -resolution))
            return false;
        orientation.resize(1, dimension);
        orientation.row(0) = mode.transpose();

        return true;
    };
    int accepted = prepare() ? 1 : 0;
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_HAVE_MPI)
    int mpi_active = 0;
    MPI_Initialized(&mpi_active);
    if (mpi_active && MPI_Allreduce(MPI_IN_PLACE, &accepted, 1, MPI_INT,
                                    MPI_MIN, MPI_COMM_WORLD) != MPI_SUCCESS)
        accepted = 0;
#endif
    if (accepted == 0) return false;

    // A full-Hessian certificate commits measured state without claiming
    // that the retained endpoint has conditioned the surrogate posterior.
    assignFinalResults(relative_center, {curvature, orientation});
    latest_mode_curvature_resolution_ = resolution;
    final_converged_ = true;
    last_negative_mode_count_ = 1;
    converged_above_energy_ceiling_ = false;
    relaxation_termination_reason_ =
        DimerRelaxationTerminationReason::ForceConverged;
    final_rotation_omega_ = std::numeric_limits<double>::quiet_NaN();
    final_rotation_residual_ = std::numeric_limits<double>::infinity();
    measured_rotation_stationary_ = false;
    measured_rotation_rounds_ = 0;
    measured_rotation_reference_ = gpr::Observation();
    measured_rotation_separation_ = 0.0;
    measured_rotation_physical_.resize(0, 0);
    measured_rotation_basis_.resize(0, 0);
    measured_rotation_actions_.resize(0, 0);
    best_measured_rotation_residual_ = std::numeric_limits<double>::infinity();
    best_measured_rotation_angle_ = std::numeric_limits<double>::quiet_NaN();
    best_measured_rotation_curvature_ =
        std::numeric_limits<double>::quiet_NaN();
    best_measured_orientation_.resize(0, 0);
    best_measured_image1_ = gpr::Observation();
    measured_index_zero_midpoint_.resize(0, 0);
    measured_index_zero_hessian_.resize(0, 0);
    last_certificate_hessian_ = symmetric;
    last_certificate_positions_ = relative_center.R;
    return true;
}

void AtomicDimer::retainMeasuredNegativeSubspace(
    const Eigen::MatrixXd& cartesian_hessian, const gpr::Coord& position)
{
    higher_order_restart_ = true;
    const Eigen::MatrixXd physical =
        gpr::optim::physicalCurvatureBasis(position, atoms_config);
    index_search_directions_.resize(0, 0);
    if (physical.cols() >= 2) {
        const Eigen::MatrixXd restricted =
            physical.transpose() * cartesian_hessian * physical;
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> measured_spectrum(
            0.5 * (restricted + restricted.transpose()));
        if (measured_spectrum.info() == Eigen::Success &&
            measured_spectrum.eigenvalues()(1) < 0.0) {
            // Restriction precedes diagonalization: projecting unrestricted
            // negative eigenvectors can lose their negative curvature. The
            // proposed pair still requires fresh measurements at this point.
            index_search_directions_ =
                physical * measured_spectrum.eigenvectors().leftCols(2);
        }
    }
}

bool AtomicDimer::restartAlongWeakMode(const Eigen::VectorXd& direction,
                                       double length,
                                       const gpr::Observation& measured_rows,
                                       pot::PotentialWrapper& potential)
{
    return restartAlongWeakMode(direction, length, measured_rows, potential,
                                Eigen::MatrixXd());
}

bool AtomicDimer::restartAlongWeakMode(const Eigen::VectorXd& direction,
                                       double length,
                                       const gpr::Observation& measured_rows,
                                       pot::PotentialWrapper& potential,
                                       const Eigen::MatrixXd& cartesian_hessian)
{
    const Eigen::VectorXd final_position = getFinalCoordOfMidPoint();
    const Eigen::Index dof = final_position.size();
    if (dof == 0 || direction.size() != dof || !direction.allFinite() ||
        !(direction.norm() > 0.0) || !(length > 0.0) ||
        !std::isfinite(length) || gpr_model == nullptr ||
        (cartesian_hessian.size() != 0 &&
         (cartesian_hessian.rows() != dof || cartesian_hessian.cols() != dof ||
          !cartesian_hessian.allFinite())))
        return false;
    if (measured_rows.R.rows() > 0 && measured_rows.G.allFinite()) {
        // The rows carry absolute oracle energies; the training set is
        // referenced to the search's zero level.
        gpr::Observation rows = measured_rows;
        aux::ProblemSetUp problem_setup;
        problem_setup.cutOffEnergy(E_zero_level, rows.E);
        retainStructuralObservation(rows);
        synchronizeObservedData();
    }
    gpr::Observation moved;
    moved.R.resize(1, dof);
    moved.R.row(0) =
        (final_position + length * direction.normalized()).transpose();
    evaluateAccurateEnergyAndForce(moved, potential,
                                   /*apply_emd_dedup=*/false);
    if (moved.E.size() == 0 || !std::isfinite(moved.E(0, 0)) ||
        !moved.G.allFinite())
        return false;
    broadcastObservation(moved);
    synchronizeObservedData();
    curvature_requires_full_refit_ = true;
    middle_point_init = moved;
    if (cartesian_hessian.size() != 0)
        retainMeasuredNegativeSubspace(cartesian_hessian, moved.R);
    if (getFinalOrientation().size() == dof)
        orient_init = getFinalOrientation();
    // The step is a finished geometry. A force still under tolerance is
    // the result; the caller measures one stencil there instead of
    // opening another force loop.
    middle_point_final = moved;
    if (forceNormForConvergence(moved) < stop_citeria_dimer.force) {
        final_converged_ = true;
        relaxation_termination_reason_ =
            DimerRelaxationTerminationReason::ForceConverged;
    }
    log_man << "Weak-mode restart: the complete stencil cannot certify the "
               "weak modes positive; continuing "
            << length << " along the softest one.\n";
    return true;
}

void AtomicDimer::resolveSurrogateNegativeModesBeforePhase(
    const gpr::Observation& midpoint, const gpr::Coord& orientation,
    pot::PotentialWrapper& potential)
{
    // A first-order saddle search acts on one unstable direction. A
    // surrogate with several negative modes at the phase start is asking the
    // dimer to descend along transverse directions nothing has measured; on
    // a band archive those modes came from the kernel's extrapolation off
    // the path and carried the search 0.1 A per phase into 2-5 eV/A forces.
    // Each surrogate negative direction beyond the lowest is measured by a
    // central difference before the phase acts on it. A measured negative
    // curvature is left to the terminal index stencil; a nonnegative one is
    // conditioned into the posterior, which removes the spurious direction
    // where it was claimed. Two calls per direction, at most the dimension
    // of the rigid complement.
    if (!want_second_negative_mode_ || gpr_model == nullptr ||
        midpoint.R.rows() != 1 || midpoint.R.cols() == 0 ||
        !(dimer_sep > 0.0) || !std::isfinite(dimer_sep))
        return;
    const Eigen::Index span =
        projectedCartesianBasis(midpoint.R, midpoint.R.cols(), atoms_config)
            .cols();
    const double separation = std::max(dimer_sep, 1.0e-3);
    std::vector<Eigen::VectorXd> measured_directions;
    for (Eigen::Index round = 0; round < span; ++round) {
        const auto mode = estimateLowestModeAndCurvatureFromGP(
            midpoint.R, &orientation, SurrogateSpectrumRequest::Spectrum);
        if (mode.first.size() != midpoint.R.size() ||
            !std::isfinite(mode.second) || last_negative_mode_count_ <= 1 ||
            additional_mode_.size() != midpoint.R.cols() ||
            !std::isfinite(additional_gp_curvature_) ||
            !(additional_gp_curvature_ < 0.0))
            return;
        const Eigen::VectorXd axis = mode.first.row(0).transpose().normalized();
        Eigen::VectorXd transverse = additional_mode_;
        transverse -= axis * axis.dot(transverse);
        const double transverse_norm = transverse.norm();
        if (!std::isfinite(transverse_norm) ||
            transverse_norm <=
                std::sqrt(std::numeric_limits<double>::epsilon()))
            return;
        transverse /= transverse_norm;
        // A direction measured in an earlier round and still claimed
        // negative, to within the dimer's own angular resolution, is one
        // the measured pair did not condition out; measuring it again adds
        // nothing and the phase proceeds with the rows it has.
        const double resolved_overlap =
            std::cos(std::isfinite(stop_citeria_dimer.angle_rotation) &&
                             stop_citeria_dimer.angle_rotation > 0.0
                         ? stop_citeria_dimer.angle_rotation
                         : 0.0);
        for (const Eigen::VectorXd& measured: measured_directions) {
            if (std::abs(measured.dot(transverse)) >= resolved_overlap) {
                log_man << "Surrogate negative mode check: "
                        << last_negative_mode_count_
                        << " surrogate negative modes remain after " << round
                        << " measured directions and the second mode was "
                           "already measured; proceeding with the measured "
                           "rows.\n";
                return;
            }
        }
        measured_directions.push_back(transverse);

        gpr::Observation plus, minus;
        plus.R = midpoint.R + separation * transverse.transpose();
        minus.R = midpoint.R - separation * transverse.transpose();
        for (gpr::Observation* probe: {&plus, &minus}) {
            evaluateAccurateEnergyAndForce(*probe, potential,
                                           /*apply_emd_dedup=*/false);
            broadcastObservation(*probe);
        }
        synchronizeObservedData();
        if (!plus.G.allFinite() || !minus.G.allFinite() ||
            plus.G.cols() != midpoint.R.cols() ||
            minus.G.cols() != midpoint.R.cols())
            return;
        const double measured_curvature =
            (plus.G.row(0) - minus.G.row(0)).dot(transverse.transpose()) /
            (2.0 * separation);
        log_man << "Surrogate negative mode check: "
                << last_negative_mode_count_
                << " surrogate negative modes at the phase start; measured "
                   "curvature "
                << measured_curvature << " along the second surrogate mode "
                << "(surrogate " << additional_gp_curvature_ << ").\n";
        if (!std::isfinite(measured_curvature) || measured_curvature < 0.0)
            return;
        // Force errors scale with probe separation, so pointwise agreement
        // cannot validate a contradicted curvature sign. Refit the full
        // model before retaining its kernel as an active correction's prior.
        curvature_requires_full_refit_ = true;
        refitGPRModel(false, plus, mode.first);
    }
}

bool AtomicDimer::resolveFlatResidualDirection(const gpr::Observation& midpoint,
                                               const gpr::Coord& orientation,
                                               pot::PotentialWrapper& potential)
{
    // The projected step left a transverse negative surrogate mode out and
    // that mode carried the residual: every phase then measured a step
    // that changed nothing (24_h2cnh: 37 phases, residual 0.29 along the
    // asserted second mode). Two calls settle the direction: a measured
    // negative curvature makes it a descent direction for the step, a
    // nonnegative one conditions the posterior on the pair and the claim
    // leaves the spectrum.
    if (pending_flat_direction_.size() != midpoint.R.cols() ||
        midpoint.R.rows() != 1 || !(dimer_sep > 0.0) ||
        !std::isfinite(dimer_sep)) {
        pending_flat_direction_.resize(0);
        return false;
    }
    Eigen::VectorXd direction = pending_flat_direction_;
    const double surrogate_curvature = pending_flat_curvature_;
    pending_flat_direction_.resize(0);
    pending_flat_curvature_ = std::numeric_limits<double>::quiet_NaN();
    const double norm = direction.norm();
    if (!std::isfinite(norm) || !(norm > 0.0)) return false;
    direction /= norm;
    if (!dimerGeometriesCoincide(midpoint.R, measured_negative_reference_)) {
        measured_negative_directions_.clear();
        measured_negative_reference_ = midpoint.R;
    }
    for (const auto& [measured, curvature]: measured_negative_directions_) {
        if (measured.size() != direction.size()) continue;
        const double overlap = measured.dot(direction);
        if (overlap * overlap > 0.5) return true;
    }
    const double separation = std::max(dimer_sep, 1.0e-3);
    gpr::Observation plus, minus;
    plus.R = midpoint.R + separation * direction.transpose();
    minus.R = midpoint.R - separation * direction.transpose();
    // The two rows measure a curvature beside the midpoint. They do not show
    // that the midpoint reached a new place, so the count of degenerate
    // probes stands.
    const gpr::Index_t degenerate_probes = consecutive_degenerate_probes_;
    for (gpr::Observation* probe: {&plus, &minus}) {
        evaluateAccurateEnergyAndForce(*probe, potential,
                                       /*apply_emd_dedup=*/false);
        broadcastObservation(*probe);
    }
    consecutive_degenerate_probes_ = degenerate_probes;
    synchronizeObservedData();
    if (!plus.G.allFinite() || !minus.G.allFinite() ||
        plus.G.cols() != midpoint.R.cols() ||
        minus.G.cols() != midpoint.R.cols())
        return false;
    const double measured_curvature =
        (plus.G.row(0) - minus.G.row(0)).dot(direction.transpose()) /
        (2.0 * separation);
    log_man << "Flat residual direction: measured curvature "
            << measured_curvature << " along the transverse surrogate mode "
            << "(surrogate " << surrogate_curvature << ").\n";
    if (!std::isfinite(measured_curvature)) return false;
    if (measured_curvature < 0.0) {
        measured_negative_directions_.emplace_back(direction,
                                                   measured_curvature);
        return true;
    }
    if (surrogate_curvature < 0.0) curvature_requires_full_refit_ = true;
    refitGPRModel(false, plus, orientation);
    return false;
}

bool AtomicDimer::projectedTrustRegionStep(const gpr::Coord& R,
                                           const gpr::Coord& F, double radius,
                                           gpr::Coord& R_new)
{
    if (measured_trial_trust_)
        radius = std::min(radius, measured_trial_trust_->radius());
    // The surrogate's quadratic model at R in the eigenbasis of its
    // projected Hessian, with the selected curvature reversed, is the
    // model of the modified surface whose minimum the dimer follows; the
    // step is its exact trust-region minimizer on the spectrum
    // (gpr::optim::spectralTrustRegionStep). A steepest-descent first
    // step scaled by a constant (the two-loop's empty memory) is what a
    // stiff mode turns into a crawl.
    //
    // A transverse curvature at or below zero has no minimizer: the
    // trust-region answer there is the boundary along that direction, the
    // transverse descent a seeded surrogate's spurious negative modes
    // turned into 0.1 A phases measured at 0.5-3 eV/A (14_hydro, 19_sn2).
    // Such a mode is left out unless the oracle measured its direction
    // negative, and the one carrying the most residual is requested for
    // measurement when the left-out modes together carry more residual
    // than the modes the step acts on.
    const SurrogateSpectrum& spectrum = surrogate_spectrum_;
    last_step_descends_measured_negative_ = false;
    if (!spectrum.valid || R.rows() != 1 || F.rows() != 1 ||
        F.cols() != R.cols() || spectrum.R.cols() != R.cols() ||
        spectrum.modes.rows() != R.cols() || spectrum.mode_index < 0 ||
        spectrum.mode_index >= spectrum.curvatures.size() || !(radius > 0.0) ||
        !std::isfinite(radius) || !F.allFinite())
        return false;
    if (!(R.row(0) - spectrum.R.row(0)).isZero(0.0) &&
        !R.row(0).isApprox(spectrum.R.row(0), 1.0e-12))
        return false;
    if (!dimerGeometriesCoincide(R, measured_negative_reference_)) {
        measured_negative_directions_.clear();
        measured_negative_reference_.resize(0, 0);
    }
    const gpr::optim::SpectralTrustRegionStep solved =
        gpr::optim::spectralTrustRegionStep(
            spectrum.curvatures, spectrum.modes, spectrum.mode_index,
            Eigen::VectorXd(F.row(0).transpose()), radius,
            measured_negative_directions_);
    if (!solved.valid) return false;
    last_step_descends_measured_negative_ = solved.descends_measured;
    pending_flat_direction_.resize(0);
    pending_flat_curvature_ = std::numeric_limits<double>::quiet_NaN();
    if (solved.request >= 0 &&
        solved.flat_residual_sq > solved.kept_residual_sq) {
        pending_flat_direction_ = spectrum.modes.col(solved.request);
        pending_flat_curvature_ = spectrum.curvatures(solved.request);
    }
    R_new = R;
    R_new.row(0) += solved.step.transpose();
    log_man << "Projected trust-region step: length=" << solved.length
            << " radius=" << radius << " sigma=" << solved.sigma
            << " selected_curvature="
            << spectrum.curvatures(spectrum.mode_index)
            << " modes=" << spectrum.curvatures.size()
            << " flat=" << solved.flat
            << " measured_descent=" << last_step_descends_measured_negative_
            << " flat_request=" << (pending_flat_direction_.size() > 0)
            << ".\n";
    return true;
}

bool AtomicDimer::restartLocalTranslation(const gpr::Coord& R,
                                          const gpr::Coord& gradient,
                                          gpr::Coord& orientation,
                                          gpr::Coord& R_new, double& curvature)
{
    const auto [mode, eigenvalue] = estimateLowestModeAndCurvatureFromGP(
        R, &orientation, SurrogateSpectrumRequest::Spectrum);
    if (mode.rows() != 1 || mode.cols() != R.cols() || !mode.allFinite() ||
        !std::isfinite(eigenvalue) || !(eigenvalue < 0.0))
        return false;
    double radius = transition_param.max_step_length;
    if (measured_trial_trust_)
        radius = std::min(radius, measured_trial_trust_->radius());
    const Eigen::VectorXd step = gpr::optim::spectralResidualStep(
        surrogate_spectrum_.curvatures, surrogate_spectrum_.modes,
        gradient.row(0).transpose(), radius);
    if (step.size() != R.cols()) return false;
    R_new = R + step.transpose();
    last_step_descends_measured_negative_ = false;
    pending_flat_direction_.resize(0);
    pending_flat_curvature_ = std::numeric_limits<double>::quiet_NaN();
    orientation = gpr::field::flatDot(orientation, mode) < 0.0 ? -mode : mode;
    curvature = eigenvalue;
    log_man << "Local force-root step: length=" << step.stableNorm()
            << " radius=" << radius << ".\n";
    return true;
}

double AtomicDimer::directionalCurvatureUncertainty(
    const gpr::Coord& R, const Eigen::VectorXd& direction)
{
    // The centered directional derivative is one linear functional of the
    // latent GP. Its variance includes both Cartesian and cross-point
    // correlations; independent measurement noise is not latent curvature.
    if (gpr_model == nullptr || R.rows() != 1 || direction.size() != R.cols() ||
        !direction.allFinite() || !(dimer_sep > 0.0) ||
        !std::isfinite(dimer_sep))
        return std::numeric_limits<double>::quiet_NaN();
    const auto start = std::chrono::steady_clock::now();
    gpr::Coord stencil(2, R.cols());
    stencil.row(0) = R.row(0) + dimer_sep * direction.transpose();
    stencil.row(1) = R.row(0) - dimer_sep * direction.transpose();
    const Eigen::Index channels = 2 * (R.cols() + 1);
    Eigen::VectorXd weights = Eigen::VectorXd::Zero(channels);
    for (Eigen::Index d = 0; d < R.cols(); ++d) {
        weights(2 * (d + 1)) = direction(d) / (2.0 * dimer_sep);
        weights(2 * (d + 1) + 1) = -weights(2 * (d + 1));
    }
    long double variance;
    long double roundoff = 0.0L;
    {
        gpr::ScopedPredictTimer timer;
        variance =
            gpr_model->calculateObservationFunctionalVariance(stencil, weights);
        if (std::isfinite(variance) && variance < 0.0L) {
            // A negative contraction requires the full posterior's roundoff
            // bound; the prior scale cannot resolve cancellation at zero.
            gpr::EigenMatrix covariance;
            gpr_model->calculateObservationPosteriorCovariance(
                stencil, covariance, false);
            variance = weights.cast<long double>().dot(
                covariance.cast<long double>() * weights.cast<long double>());
            const long double scale =
                weights.cast<long double>().cwiseAbs().dot(
                    covariance.cast<long double>().cwiseAbs() *
                    weights.cast<long double>().cwiseAbs());
            roundoff = 8.0L * channels *
                       std::numeric_limits<double>::epsilon() * scale;
        }
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    gp_predict_seconds_ += seconds;
    gp_predict_variance_seconds_ += seconds;
    ++gp_predict_calls_;
    ++gp_predict_variance_calls_;
    if (!std::isfinite(variance) || variance < -roundoff)
        return std::numeric_limits<double>::quiet_NaN();
    return std::sqrt(static_cast<double>(std::max(0.0L, variance)) *
                     gpr_model->reportedVarianceCalibrationFactor());
}

void AtomicDimer::prepareIndexOneProjection(const gpr::Coord& R)
{
    index_one_clamped_modes_.clear();
    last_asserted_negative_modes_ = 0;
    const auto& spectrum = surrogate_spectrum_;
    if (!spectrum.valid || R.rows() != spectrum.R.rows() ||
        R.cols() != spectrum.R.cols() || !R.isApprox(spectrum.R, 1.0e-12))
        return;
    // Clamp only transverse negative curvatures that the posterior cannot
    // distinguish from zero. Asserted negative curvatures remain available
    // to the measured index stencil. This projection belongs to the contour
    // force; refinement uses the raw spectrum and measured negative modes.
    for (Eigen::Index k = 0; k < spectrum.curvatures.size(); ++k) {
        if (k == spectrum.mode_index || !(spectrum.curvatures(k) < 0.0))
            continue;
        const Eigen::VectorXd mode = spectrum.modes.col(k);
        const double sigma = directionalCurvatureUncertainty(R, mode);
        if (std::isfinite(sigma) && spectrum.curvatures(k) < -sigma) {
            ++last_asserted_negative_modes_;
            continue;
        }
        index_one_clamped_modes_.emplace_back(spectrum.curvatures(k), mode);
    }
}

void AtomicDimer::applyIndexOneProjection(const Eigen::VectorXd& direction,
                                          Eigen::VectorXd& action) const
{
    // H_proj v = H v - sum_k lambda_k (u_k . v) u_k over the clamped
    // pairs: the action of the nearest index-one matrix.
    if (action.size() != direction.size()) return;
    for (const auto& [value, mode]: index_one_clamped_modes_) {
        if (mode.size() != direction.size()) continue;
        action -= value * mode.dot(direction) * mode;
    }
}

double AtomicDimer::forceNormForConvergence(
    const Eigen::Ref<const Eigen::RowVectorXd>& gradient) const
{
    return gpr::forceNorm(gradient, convergence_force_norm);
}

double AtomicDimer::forceNormForConvergence(
    const Eigen::Ref<const Eigen::RowVectorXd>& positions,
    const Eigen::Ref<const Eigen::RowVectorXd>& gradient) const
{
    if (!project_rigid_modes_for_convergence_ || is_subsystem(atoms_config) ||
        positions.size() != gradient.size() || positions.size() == 0 ||
        positions.size() % 3 != 0 || !positions.allFinite()) {
        return forceNormForConvergence(gradient);
    }
    gpr::Coord geometry(1, positions.size());
    geometry.row(0) = positions;
    Eigen::VectorXd projected = gradient.transpose();
    dimer::project_out_rot_trans_with_feedback(geometry, projected);
    const Eigen::RowVectorXd projected_row = projected.transpose();
    return forceNormForConvergence(projected_row);
}

double AtomicDimer::forceNormForConvergence(const gpr::Observation& obs) const
{
    if (obs.R.rows() < 1 || obs.G.rows() < 1 || obs.R.cols() != obs.G.cols()) {
        return std::numeric_limits<double>::infinity();
    }
    return forceNormForConvergence(obs.R.row(0), obs.G.row(0));
}

double AtomicDimer::surrogateForceTolerance(
    const gpr::Observation& oracle_middle_point) const
{
    const double floor = stop_citeria_dimer.force * 0.1;
    if (!(std::isfinite(divisor_stop_criteria_gpr) &&
          divisor_stop_criteria_gpr > 0.0)) {
        return floor;
    }
    const double force = otgpd_search_ && oracle_middle_point.G.size() > 0
                             ? oracle_middle_point.G.cwiseAbs().maxCoeff()
                             : forceNormForConvergence(oracle_middle_point);
    if (!std::isfinite(force)) return floor;
    return std::max(force / divisor_stop_criteria_gpr, floor);
}

double AtomicDimer::bestObservedForceNorm() const
{
    double best = std::numeric_limits<double>::infinity();
    for (Eigen::Index row = 0; row < all_obs.G.rows(); ++row) {
        if (row < all_obs.R.rows()) {
            best = std::min(best, forceNormForConvergence(all_obs.R.row(row),
                                                          all_obs.G.row(row)));
        }
    }
    return best;
}

bool AtomicDimer::isRotationalConvergenceReached(const gpr::Coord& orient,
                                                 gpr::Observation& middle_point)
{
    dimer::Dimer dimer(dimer_sep, is_subsystem(atoms_config));
    dimer.bindRgminTranslation(rgmin_trans_.get());
    gpr::Coord F_rot;
    gpr::Coord G01_loc;
    bool is_convergence_rached = false;

    G01_loc = middle_point.G;
    gpr::field::appendRows(G01_loc, image1.G);

    dimer.rotateForce(G01_loc, orient, F_rot);

    double omega = dimer.estimateRotationalAngle(orient, G01_loc, F_rot);

    if (omega <= stop_citeria_dimer.angle_rotation)
        is_convergence_rached = true;
    else
        is_convergence_rached = false;

    return is_convergence_rached;
}

bool AtomicDimer::isApproximateRotationalConvergenceReached(
    const gpr::Coord& orient, const gpr::Observation& approx_obs,
    const double stop_criteria)
{
    if (stop_criteria <= 0.0 || !std::isfinite(stop_criteria)) return false;
    if (orient.rows() != 1 || orient.cols() == 0) return false;
    if (approx_obs.G.rows() < 2 || approx_obs.G.cols() != orient.cols())
        return false;
    if (!orient.allFinite() || !approx_obs.G.allFinite()) return false;

    dimer::Dimer dimer(dimer_sep, is_subsystem(atoms_config));
    dimer.bindRgminTranslation(rgmin_trans_.get());
    gpr::Coord F_rot;
    dimer.rotateForce(approx_obs.G, orient, F_rot);
    const double omega =
        dimer.estimateRotationalAngle(orient, approx_obs.G, F_rot);

    return std::isfinite(omega) && omega <= stop_criteria;
}

namespace {

bool sameDimerCoordinates(const gpr::Coord& left, const gpr::Coord& right)
{
    return left.rows() == right.rows() && left.cols() == right.cols() &&
           (left.size() == 0 || (left.array() == right.array()).all());
}

// A positive tolerance contains the zero angle of an unchanged axis. The
// angle test reports that as convergence only for a completed step, so a
// step that stays outside the tolerance without moving the axis was refused.
// An axis with a NaN or an infinite component is not a direction, and a step
// that ends on one was refused too.
bool finiteDifferenceRotationWasRefused(const double stop_criteria,
                                        bool terminated,
                                        const gpr::Coord& orient,
                                        const gpr::Coord& orient_before)
{
    return !terminated && stop_criteria > 0.0 &&
           (!orient.allFinite() || sameDimerCoordinates(orient, orient_before));
}

}  // namespace

bool AtomicDimer::rotateDimer(const double stop_criteria, gpr::Coord& orient,
                              gpr::LBFGSInfo& rot_info,
                              gpr::Observation& middle_point,
                              gpr::Observation& approx_obs)
{
    dimer::Dimer dimer(dimer_sep, is_subsystem(atoms_config));
    dimer.bindRgminTranslation(rgmin_trans_.get());
    // UA-Dimer: hand the rotation the surrogate's per-degree-of-freedom force
    // variance at THIS geometry, so it removes the axial component in the
    // Sigma^{-1} metric. Probed fresh rather than reusing the gate's scratch:
    // that buffer belongs to whatever query last filled it, and a variance
    // from the wrong geometry would steer the rotation with stale anisotropy.
    if (uncertainty_aware_rotation_ && gpr_model != nullptr &&
        middle_point.R.rows() == 1 && middle_point.R.cols() > 0) {
        gpr::Observation rotation_variance;
        rotation_variance.R = middle_point.R;
        calculateApproximateVariance(rotation_variance);
        if (rotation_variance.G.rows() >= 1 &&
            rotation_variance.G.cols() == orient.cols() &&
            rotation_variance.G.row(0).allFinite()) {
            dimer.setForceVariance(rotation_variance.G.row(0).transpose());
        }
    }
    gpr::Observation observed{
        middle_point};  // observed coordinates, energy and gradient of
                        // the middle point and the image 1
                        // For starters it can just be the approx_obs
    gpr::Observation reduced_obs;
    gpr::Coord orient_old;
    double curv_dummy = 0;  // dummy variable
    bool terminate_loop = false;

    // if necessary, rotate the dimer and re-calculate approximated energy and
    // gradient at image 1
    orient_old = orient;

    bool used_analytic_hessian = false;
    bool endpoint_is_measured = false;
    const bool can_use_analytic_hessian =
        gpr_model != nullptr && gpr_model->hasReusableHssvdPosterior() &&
        middle_point.R.rows() == 1 && middle_point.R.cols() > 0 &&
        approx_obs.G.rows() >= 1 &&
        approx_obs.G.cols() == middle_point.R.cols() &&
        approx_obs.E.rows() >= 1 && approx_obs.E.cols() >= 1 &&
        approx_obs.G.row(0).allFinite() && approx_obs.E.allFinite();
    if (can_use_analytic_hessian) {
        gpr::GaussianProcessRegression::PreparedHssvdHessianVector
            prepared_hssvd;
        const bool have_prepared_hssvd =
            gpr_model->prepareMeanHessianVectorHssvd(middle_point.R,
                                                     prepared_hssvd);
        auto apply_hssvd_hvp = [&](const Eigen::VectorXd& dx,
                                   Eigen::VectorXd& hv) -> bool {
            if (have_prepared_hssvd)
                return gpr_model->applyMeanHessianVectorHssvd(prepared_hssvd,
                                                              dx, hv);
            return gpr_model->calculateMeanHessianVectorDispatched(
                middle_point.R, dx, hv);
        };
        auto image1_evaluator = [&](gpr::Observation& candidate) -> bool {
            if (candidate.R.rows() != 1 ||
                candidate.R.cols() != middle_point.R.cols() ||
                !candidate.R.allFinite())
                return false;
            calculateApproximatePotential(candidate);
            return candidate.G.rows() == 1 &&
                   candidate.G.cols() == middle_point.R.cols() &&
                   candidate.E.rows() == 1 && candidate.E.cols() == 1 &&
                   candidate.G.allFinite() && candidate.E.allFinite();
        };

        gpr::Observation trial_observed{middle_point};
        gpr::Coord trial_orient = orient;
        double trial_curv = 0.0;
        const dimer::Dimer::RotationStepResult result = dimer.rotateWithHessian(
            middle_point.R, orient_old, approx_obs.G, false, image1_evaluator,
            trial_orient, trial_curv, trial_observed, apply_hssvd_hvp);
        if (result != dimer::Dimer::RotationStepResult::EvaluationFailed) {
            observed = trial_observed;
            orient = trial_orient;
            curv_dummy = trial_curv;
            used_analytic_hessian = true;
            endpoint_is_measured = true;
        }
    }

    if (!used_analytic_hessian) {
        dimer.rotate(middle_point.R, orient_old, approx_obs.G, POTENTIAL_GP,
                     stop_criteria, false, all_obs, gpr_model, rot_info, orient,
                     curv_dummy, observed);
        endpoint_is_measured = true;
    }

    // A refused finite-difference step clears the image and leaves the
    // axis. The midpoint staged into `observed` is not an evaluated
    // endpoint. The angle test is the rotation tolerance of a completed
    // step, so a cleared image is not inside that tolerance.
    const bool rotation_refused =
        !used_analytic_hessian && observed.R.size() == 0;
    if (rotation_refused) observed = middle_point;

    // An axis with a NaN or an infinite component is not a direction. The
    // caller's image stays as it was.
    if (!orient.allFinite()) return false;

    if (observed.R.size() != 0) {
        // NOTE: inline updateLocation for image 1
        for (gpr::Index_t n = 0; n < approx_obs.R.cols(); ++n) {
            approx_obs.R(1, n) =
                middle_point.R(0, n) + orient(0, n) * dimer_sep;
        }

        const bool matching_endpoint =
            endpoint_is_measured && observed.R.rows() == 1 &&
            observed.R.cols() == approx_obs.R.cols() &&
            observed.G.rows() == 1 &&
            observed.G.cols() == approx_obs.G.cols() &&
            observed.E.rows() == 1 && observed.E.cols() == 1 &&
            observed.G.allFinite() && observed.E.allFinite() &&
            (observed.R.row(0) - approx_obs.R.row(1)).squaredNorm() == 0.0;
        if (matching_endpoint) {
            reduced_obs = std::move(observed);
        } else {
            gpr::field::appendRow(reduced_obs.R, approx_obs.R, 1);
            calculateApproximatePotential(reduced_obs);
        }

        for (gpr::Index_t j = 0; j < approx_obs.R.cols(); ++j) {
            approx_obs.R(1, j) = reduced_obs.R(0, j);
            approx_obs.G(1, j) = reduced_obs.G(0, j);
        }
        approx_obs.E(0, 1) = reduced_obs.E(0, 0);

        terminate_loop =
            !rotation_refused &&
            checkRotationalConvergence(orient, orient_old, stop_criteria);
    } else {
        terminate_loop = false;
        log_man << "Dimer rotation produced no image; not converged.\n";
    }

    return terminate_loop;
}

bool AtomicDimer::checkRotationalConvergence(const gpr::Coord& orient,
                                             const gpr::Coord& orient_old,
                                             const double stop_criteria)
{
    // A dimer and its sign flip describe the same axis.
    const double angle = gpr::safemath::kahanAcuteAxisAngle(orient, orient_old);
    return std::isfinite(angle) && angle < stop_criteria;
}

bool AtomicDimer::isRotationCurvatureInformative(
    const double curvature) const noexcept
{
    return std::isfinite(curvature) && curvature < 0.0;
}

double AtomicDimer::exactEmdDuplicateThreshold(
    const gpr::Coord& query) const noexcept
{
    const double floor = std::sqrt(std::numeric_limits<double>::epsilon());
    const double norm = gpr::safemath::blueNorm2(query);
    if (std::isfinite(norm)) return floor * std::max(1.0, norm);
    if (!query.allFinite()) return floor;
    // The norm itself can overflow while the scaled threshold still fits.
    double scaled = 0.0;
    for (Eigen::Index i = 0; i < query.size(); ++i)
        scaled = std::hypot(scaled, floor * query.data()[i]);
    return scaled;
}

void AtomicDimer::setKappaDimer(double beta)
{
    if (!std::isfinite(beta) || beta < 0.0)
        throw std::invalid_argument(
            "kappa dimer beta must be finite and nonnegative");
    if (beta == 0.0) {
        kappa_dimer_beta_ = 0.0;
        kappa_dimer_client_.reset();
        return;
    }
    const auto& client = saddleClient();
    if (!client.hasKappaDimer())
        throw std::runtime_error(
            "kappa dimer requires the linked rgsaddle kappa force ABI: " +
            client.lastMessage());
    kappa_dimer_beta_ = beta;
    if (rgmin_trans_) rgmin_trans_->forget();
}

void AtomicDimer::resetTranslationHistory(gpr::LBFGSInfo& history)
{
    // Secants belong to one posterior, active coordinate space and accepted
    // translation sequence, independently of the selected L-BFGS backend.
    history.clear();
    if (rgmin_trans_) rgmin_trans_->forget();
}

void AtomicDimer::translateDimer(const gpr::Observation& middle_point,
                                 const gpr::Coord& orient,
                                 const gpr::Observation& approx_obs,
                                 const double curvature,
                                 gpr::LBFGSInfo& trans_info, gpr::Coord& R_new)
{
    dimer::Dimer dimer(dimer_sep, is_subsystem(atoms_config));
    dimer.setProjectRotations(
        !gpr::geometry::cellIsMicLattice(atoms_config.cell));
    dimer.bindRgminTranslation(rgmin_trans_.get());
    gpr::Coord G01_approx_negative;

    gpr::field::appendRow(G01_approx_negative, approx_obs.G, 0);
    G01_approx_negative *= -1.;

    if (kappa_dimer_beta_ == 0.0) {
        if (kappa_dimer_refining_) resetTranslationHistory(trans_info);
        kappa_dimer_refining_ = false;
        if (curvature < 0.0 &&
            projectedTrustRegionStep(middle_point.R, G01_approx_negative,
                                     transition_param.max_step_length, R_new))
            return;
        dimer.translate(middle_point.R, orient, G01_approx_negative, curvature,
                        transition_param, trans_info, R_new);
        return;
    }
    const Eigen::Index dof = middle_point.R.cols();
    Eigen::MatrixXd excluded(dof, 0);
    if (!is_subsystem(atoms_config))
        excluded = dimer::rigid_motion_basis(
            middle_point.R,
            !gpr::geometry::cellIsMicLattice(atoms_config.cell));
    const Eigen::VectorXd gradient = approx_obs.G.row(0).transpose();
    // The contour force is a basin constraint: it keeps a dimer that has
    // not yet reached a ridge from converging to a saddle of another basin.
    // At certified negative curvature along the dimer the search is on the
    // ridge, and Xiao's near-saddle protocol sets both switching
    // coefficients to unity, the ordinary dimer force. Near a saddle the
    // contour mode is the dimer mode itself: kappa = -nu/|g| diverges as
    // the gradient vanishes, the parallel coefficient tends to -1, and the
    // contour force walks the dimer back down its own mode. A gradient
    // threshold on the switch (12_h2co: 55 of 57 phases measured a step
    // that raised the residual, the search alternating between the two
    // forces) only moves where that happens.
    const bool refine = curvature < 0.0;
    if (refine != kappa_dimer_refining_) resetTranslationHistory(trans_info);
    kappa_dimer_refining_ = refine;
    if (refine) {
        log_man << "Kappa dimer refinement: curvature=" << curvature
                << " hessian_actions=0\n";
        if (projectedTrustRegionStep(middle_point.R, G01_approx_negative,
                                     transition_param.max_step_length, R_new))
            return;
        dimer.translate(middle_point.R, orient, G01_approx_negative, curvature,
                        transition_param, trans_info, R_new);
        return;
    }
    prepareIndexOneProjection(middle_point.R);
    const auto hessian = gpr_model->prepareMeanHessian(middle_point.R);
    std::function<bool(const Eigen::VectorXd&, Eigen::VectorXd&)> action =
        [&](const Eigen::VectorXd& v, Eigen::VectorXd& hv) {
            const bool ok = hessian && hessian(v, hv);
            if (ok) applyIndexOneProjection(v, hv);
            return ok;
        };
    const auto callback = [](void* user, int64_t n, const double* v,
                             double* hv) -> int {
        auto& apply = *static_cast<decltype(action)*>(user);
        try {
            Eigen::VectorXd result;
            if (!apply(Eigen::Map<const Eigen::VectorXd>(v, n), result) ||
                result.size() != n || !result.allFinite())
                return -1;
            Eigen::Map<Eigen::VectorXd>(hv, n) = result;
            return 0;
        } catch (...) {
            return -1;
        }
    };
    // Pass the minor from the linked library.
    auto& client = saddleClient();
    const std::uint32_t kappa_abi_minor = client.abiMinor();
    gpr_rgsaddle_kappa_config_t config{
        {GPR_RGSADDLE_ABI_MAJOR, kappa_abi_minor},
        kappa_dimer_beta_,
        1e-5,
        100,
        12,
        14};
    gpr_rgsaddle_kappa_report_t report{};
    gpr::Coord force(1, dof);
    const int status = client.kappaDimerForce(
        &config, dof, gradient.data(), orient.data(), excluded.cols(),
        excluded.data(), callback, &action, force.data(), &report);
    if (status != 0) {
        // A refused kappa force (a non-finite surrogate Hessian action at
        // this midpoint, a solver failure) is a statement about the
        // surrogate here, not a reason to end the search: the plain dimer
        // translation on the surrogate gradient takes the step, and the
        // measured checks of the outer loop judge it. A non-finite
        // gradient leaves the midpoint in place for the same judgement.
        log_man << "Kappa dimer force unavailable (rgsaddle status " << status
                << "); plain dimer translation on the surrogate gradient.\n";
        if (!G01_approx_negative.allFinite()) {
            R_new = middle_point.R;
            return;
        }
        dimer.translate(middle_point.R, orient, G01_approx_negative, curvature,
                        transition_param, trans_info, R_new);
        return;
    }
    log_man << "Kappa dimer: kappa=" << report.kappa
            << " tangent_curvature=" << report.tangent_curvature
            << " hessian_actions=" << report.hessian_actions << "\n";
    dimer.translateWithForce(middle_point.R, force, transition_param,
                             trans_info, R_new);
}

bool AtomicDimer::updateActiveFrozenAtoms(const gpr::Coord& R_new,
                                          gpr::LBFGSInfo& rot_info,
                                          gpr::LBFGSInfo& trans_info)
{
    aux::ProblemSetUp setup;
    bool atoms_were_updated = false;

    if (debug_level == DEBUG_L1 || debug_level == DEBUG_L2 ||
        debug_level == DEBUG_L3) {
        log_man << "Frozen:: "
                << atoms_config.atoms_froz_active.positions.size()
                << " active, "
                << atoms_config.atoms_froz_inactive.positions.size()
                << " inactive\n"
                << "Moving:: " << atoms_config.atoms_mov.positions.size()
                << " Total:: " << atoms_config.positions.size() << "\n";
    }

    if (std::isfinite(actdist_fro)) {
        atoms_were_updated =
            setup.activateFrozenAtoms(R_new, actdist_fro, atoms_config);
        active_frozen_count_ = static_cast<gpr::Index_t>(
            atoms_config.atoms_froz_active.positions.cols() / 3);
        if (atoms_were_updated) {
            ++active_set_change_count_;
            if (profile_phase_timing_) {
                log_man << "Active-frozen-set change #"
                        << active_set_change_count_ << ": now "
                        << active_frozen_count_ << " active frozen atoms.\n";
            }
            log_man << "More frozen atoms activated. Syncing GPR.\n";

            // Keep the GPR model descriptor tables aligned with the
            // active/frozen atom partition used by the dimer.
            gpr_model->updateConfiguration(atoms_config);

            // The optimizer histories depend on the active coordinate
            // subspace and are reset when that subspace changes.
            rot_info.clear();
            resetTranslationHistory(trans_info);

            // Hyperparameters are re-optimized after the configuration is
            // synchronized in performRotationAndTranslationWithGPR.
        }
    }
    return atoms_were_updated;
}

void AtomicDimer::setMeasuredTrialAnchor(const gpr::Coord& measured)
{
    measured_trial_anchor_ = measured;
    measured_trial_region_.setTrainingData(measured_trial_anchor_);
}

void AtomicDimer::shrinkMeasuredTrialTrust(double displacement,
                                           const gpr::Coord& accepted)
{
    if (!measured_trial_trust_) {
        gpr::ScaleFreeTrustConfig trust;
        trust.tau = 1.0;
        // The acquisition radius is independent of the roundoff criterion
        // for numerical stagnation.
        trust.radius_floor = 1e-6;
        trust.radius_ceiling =
            std::max(displacement, transition_param.max_step_length);
        measured_trial_trust_.emplace(trust);
        measured_trial_trust_->initFromTrainingSpread(displacement);
    } else if (displacement < measured_trial_trust_->radius()) {
        measured_trial_trust_->initFromTrainingSpread(displacement);
    }
    measured_trial_trust_->updateRadiusFromRhoValue(0.0);
    setMeasuredTrialAnchor(accepted);
}

void AtomicDimer::recordOracleTrialFailure(const std::string& what)
{
    ++consecutive_oracle_failures_;
    log_man << "True-PES evaluation failed (" << consecutive_oracle_failures_
            << " of at most " << kMaxConsecutiveOracleFailures
            << " in a row): " << what << "; rejecting the trial.\n";
    if (consecutive_oracle_failures_ > kMaxConsecutiveOracleFailures)
        throw std::runtime_error(
            "the oracle failed at " +
            std::to_string(consecutive_oracle_failures_) +
            " consecutive trial geometries, past the bound of " +
            std::to_string(kMaxConsecutiveOracleFailures) + "; last: " + what);
}

bool AtomicDimer::limitMeasuredTrial(const gpr::Coord& current,
                                     gpr::Coord& proposed)
{
    if (!measured_trial_trust_ || current.rows() != 1 || proposed.rows() != 1 ||
        measured_trial_anchor_.rows() != 1 ||
        current.cols() != proposed.cols() ||
        measured_trial_anchor_.cols() != current.cols())
        return false;
    const double radius = measured_trial_trust_->radius();
    Eigen::VectorXd start = current.row(0).transpose();
    if (!measured_trial_region_.isWithinTrust(start, radius))
        start = measured_trial_anchor_.row(0).transpose();
    Eigen::VectorXd bounded = proposed.row(0).transpose();
    measured_trial_region_.projectLineToTrustBoundary(
        start, proposed.row(0).transpose(), radius, bounded);
    if ((bounded.array() == proposed.row(0).transpose().array()).all())
        return false;
    proposed.row(0) = bounded.transpose();
    return true;
}

std::vector<int> AtomicDimer::contactDomainAtomicNumbers(
    Eigen::Index moving_count, Eigen::Index frozen_active_count) const
{
    // Moving atoms first, then the active frozen atoms, matching the
    // coordinate layout the contact limiter assembles. Frozen atoms get
    // their numbers only when every frozen atom is active, so the order
    // is the frame's; otherwise their pairs keep the scalar floor.
    std::vector<int> numbers;
    const Eigen::Index n_atoms = atoms_config.atomicNrs.size();
    if (n_atoms <= 0 || atoms_config.is_frozen.size() != n_atoms)
        return numbers;
    std::vector<int> moving, frozen;
    for (Eigen::Index a = 0; a < n_atoms; ++a) {
        const int z = static_cast<int>(atoms_config.atomicNrs(0, a));
        if (atoms_config.is_frozen(0, a) == MOVING_ATOM)
            moving.push_back(z);
        else
            frozen.push_back(z);
    }
    if (static_cast<Eigen::Index>(moving.size()) != moving_count)
        return numbers;
    numbers = moving;
    if (static_cast<Eigen::Index>(frozen.size()) == frozen_active_count)
        numbers.insert(numbers.end(), frozen.begin(), frozen.end());
    return numbers;
}

bool AtomicDimer::limitTranslation(const gpr::Coord& R,
                                   gpr::LBFGSInfo& trans_info,
                                   gpr::Coord& R_new, bool* measured_boundary)
{
    const bool limited = limitTranslationGeometry(R, trans_info, R_new);
    const bool measured_limited = limitMeasuredTrial(R, R_new);
    if (measured_boundary) *measured_boundary = measured_limited;
    if (measured_limited) {
        resetTranslationHistory(trans_info);
        return true;
    }
    return limited;
}

bool AtomicDimer::limitTranslationGeometry(const gpr::Coord& R,
                                           gpr::LBFGSInfo& trans_info,
                                           gpr::Coord& R_new)
{
    aux::Distance distance;
    gpr::FieldMatrixd R_diff;
    gpr::FieldMatrixd dist;
    gpr::FieldMatrixd step_length_atomwise;
    double tmp = 0.;
    double step_coeff = 0.;
    gpr::FieldMatrixd steplength_atomwise_limit;
    bool step_length_is_larger_than_limit = false;

    R_diff = R_new - R;

    // atom-wise step lengths
    step_length_atomwise.resize(R.rows(), R.cols() / 3);
    step_length_atomwise.setZero();
    for (gpr::Index_t i = 0; i < R_new.rows(); ++i) {
        for (gpr::Index_t j = 0; j < R_new.cols(); j += 3) {
            double x = R_new(i, j) - R(i, j);
            double y = R_new(i, j + 1) - R(i, j + 1);
            double z = R_new(i, j + 2) - R(i, j + 2);
            *(step_length_atomwise.data() + j / 3) +=
                sqrt(x * x + y * y + z * z);
        }
    }

    distance.mindist_interatomic(R, atoms_config, dist);
    steplength_atomwise_limit.resize(1, dist.size());
    tmp = 0.5 * (1. - ratio_at_limit);
    for (gpr::Index_t n = 0; n < steplength_atomwise_limit.size(); ++n) {
        *(steplength_atomwise_limit.data() + n) = tmp * *(dist.data() + n);
    }

    for (gpr::Index_t n = 0; n < steplength_atomwise_limit.size(); ++n) {
        if (*(step_length_atomwise.data() + n) >
            0.99 * *(steplength_atomwise_limit.data() + n)) {
            step_length_is_larger_than_limit = true;
            break;
        }
    }

    if (step_length_is_larger_than_limit) {
        step_coeff = std::numeric_limits<double>::max();
        for (gpr::Index_t n = 0; n < steplength_atomwise_limit.size(); ++n) {
            tmp = *(steplength_atomwise_limit.data() + n) /
                  *(step_length_atomwise.data() + n);
            if (tmp < step_coeff) {
                step_coeff = tmp;
            }
        }
        step_coeff *= 0.99;

        R_new = R + (R_new - R) * step_coeff;

        resetTranslationHistory(trans_info);
    }

    if (!otgpd_search_ && ratio_at_limit > 0.0 && ratio_at_limit < 1.0 &&
        std::isfinite(seed_min_interatomic_) && seed_min_interatomic_ > 0.0) {
        std::array<double, 9> cell{};
        std::copy_n(atoms_config.cell, cell.size(), cell.begin());
        const auto& frozen = atoms_config.atoms_froz_active.positions;
        const Eigen::Index moving_count = R.cols() / 3;
        gpr::geometry::ElementPairContactFloor floor(
            ratio_at_limit * seed_min_interatomic_,
            contactDomainAtomicNumbers(moving_count, frozen.size() / 3));
        const auto assemble = [&](const Eigen::VectorXd& point) {
            Eigen::VectorXd all_positions(point.size() + frozen.size());
            all_positions.head(point.size()) = point;
            if (frozen.size() > 0)
                all_positions.tail(frozen.size()) = frozen.row(0).transpose();
            return all_positions;
        };
        // The starting midpoint is a geometry the user supplied as ordinary;
        // an element floor it violates (a Lennard-Jones solid under a
        // chemical label) takes its scale from it.
        if (contact_reference_geometries_.cols() == R.cols()) {
            std::vector<Eigen::VectorXd> references;
            references.reserve(
                static_cast<std::size_t>(contact_reference_geometries_.rows()));
            for (Eigen::Index i = 0; i < contact_reference_geometries_.rows();
                 ++i)
                references.push_back(
                    assemble(contact_reference_geometries_.row(i).transpose()));
            floor.calibrateToGeometries(references, cell, moving_count);
        }
        const Eigen::VectorXd constrained =
            gpr::geometry::limitPairDistanceStep(
                R.row(0).transpose(), R_new.row(0).transpose(), 1.0,
                [&](const Eigen::VectorXd& point) {
                    return floor.minimumRatio(assemble(point), cell,
                                              moving_count);
                });
        if ((constrained.array() != R_new.row(0).transpose().array()).any()) {
            R_new.row(0) = constrained.transpose();
            resetTranslationHistory(trans_info);
            step_length_is_larger_than_limit = true;
        }
    }
    return step_length_is_larger_than_limit;
}

bool AtomicDimer::retractTranslation(const gpr::Coord& R, gpr::Coord& R_new,
                                     bool* measured_boundary)
{
    const bool retracted = retractTranslationGeometry(R, R_new);
    const bool measured_limited = retracted && limitMeasuredTrial(R, R_new);
    if (measured_boundary) *measured_boundary = measured_limited;
    return retracted;
}

bool AtomicDimer::retractTranslationGeometry(const gpr::Coord& R,
                                             gpr::Coord& R_new)
{
    if (R.rows() != 1 || R_new.rows() != 1 || R.cols() != R_new.cols() ||
        R.cols() < 6 || R.cols() % 3 != 0 || !R.allFinite() ||
        !R_new.allFinite()) {
        if (R.rows() == 1 && R.cols() >= 6 && R.cols() % 3 == 0 &&
            R.allFinite()) {
            R_new = R;
        }
        return false;
    }
    const int n_atoms = static_cast<int>(R.cols() / 3);
    const Eigen::VectorXd positions = R.row(0).transpose();
    const Eigen::VectorXd step = (R_new - R).row(0).transpose();
    if ((step.array() == 0.0).all()) {
        R_new = R;
        return true;
    }
    std::array<double, 9> cell{};
    std::copy_n(atoms_config.cell, cell.size(), cell.begin());
    std::vector<char> moving(static_cast<std::size_t>(n_atoms), 1);
    if (atoms_config.is_frozen.rows() == 1 &&
        atoms_config.is_frozen.cols() == n_atoms) {
        for (int atom = 0; atom < n_atoms; ++atom) {
            moving[static_cast<std::size_t>(atom)] =
                atoms_config.is_frozen(0, atom) == 0 ? 1 : 0;
        }
    }
    try {
        auto primitives = gpr::geometry::primitiveTopologyFromGeometry(
            n_atoms, positions, moving, gpr::geometry::BondGraphKind::Gabriel,
            cell);
        if (primitives.empty()) {
            R_new = R;
            return false;
        }
        const gpr::geometry::InternalCoordinateSet coords(
            n_atoms, std::move(moving), std::move(primitives), cell);
        const Eigen::VectorXd retracted =
            gpr::geometry::retractRestrictedStep(coords, positions, step);
        if (retracted.size() != positions.size() || !retracted.allFinite()) {
            log_man << "Internal-coordinate retraction failed; the trial "
                       "was not replaced.\n";
            R_new = R;
            return false;
        }
        if ((retracted.array() == positions.array()).all()) {
            R_new = R;
            return true;
        }
        R_new.row(0) = retracted.transpose();
        return true;
    } catch (const gpr::geometry::InternalCoordinateRetractionFailed&) {
        log_man << "Internal-coordinate retraction failed; the trial "
                   "was not replaced.\n";
        R_new = R;
        return false;
    } catch (const gpr::geometry::UndefinedInternalCoordinate&) {
        log_man << "Internal-coordinate retraction failed; a primitive is "
                   "undefined and the trial was not replaced.\n";
        R_new = R;
        return false;
    } catch (const std::invalid_argument&) {
        log_man << "Internal-coordinate retraction failed; the trial "
                   "was not replaced.\n";
        R_new = R;
        return false;
    } catch (const std::runtime_error&) {
        log_man << "Internal-coordinate retraction failed; the trial "
                   "was not replaced.\n";
        R_new = R;
        return false;
    }
}

double AtomicDimer::shortestKernelLengthScale() const noexcept
{
    if (gpr_model == nullptr) return std::numeric_limits<double>::quiet_NaN();
    const auto& scales =
        gpr_model->getSexpAtCovarianceFunction().getLengthScaleRef();
    double shortest = std::numeric_limits<double>::infinity();
    for (Eigen::Index i = 0; i < scales.size(); ++i) {
        const double value = scales(i);
        if (std::isfinite(value) && value > 0.0)
            shortest = std::min(shortest, value);
    }
    return std::isfinite(shortest) ? shortest
                                   : std::numeric_limits<double>::quiet_NaN();
}

void AtomicDimer::recordPredictedMeasuredAgreement(
    const gpr::Observation& predicted, const gpr::Observation& measured)
{
    if (predicted.E.size() == 0 || measured.E.size() == 0 ||
        predicted.G.rows() < 1 || measured.G.rows() < 1 ||
        predicted.G.cols() != measured.G.cols() || measured.R.rows() < 1)
        return;
    const double energy_error = std::abs(predicted.E(0, 0) - measured.E(0, 0));
    gpr::Coord error(1, measured.G.cols());
    error.row(0) = measured.G.row(0) - predicted.G.row(0);
    const double force_error =
        forceNormForConvergence(measured.R.row(0), error.row(0));
    const double force_scale = dimerPosteriorActionForceScale(
        forceNormForConvergence(measured), stop_citeria_dimer.force);
    const double length_scale = shortestKernelLengthScale();
    if (!std::isfinite(energy_error) || !std::isfinite(force_error) ||
        !std::isfinite(force_scale) || !std::isfinite(length_scale))
        return;
    model_force_error_ = force_error;
    model_force_scale_ = force_scale;
    model_energy_error_ = energy_error;
    model_energy_scale_ = force_scale * length_scale;
}

AtomicDimer::InterAtomicTrustDistance
AtomicDimer::evaluateInterAtomicTrustDistance(const gpr::Coord& R_new,
                                              const gpr::Coord& R_all) const
{
    InterAtomicTrustDistance trust;
    aux::Distance distance;
    gpr::FieldMatrixd dist;
    if (early_params._use_adaptive_threshold) {
        const int num_data_points = static_cast<int>(all_obs.E.size());

        const double t_min = early_params._adaptive_t_min;
        const double delta_t_explore = early_params._adaptive_delta_explore;
        const int n_half = std::max(1, early_params._adaptive_half_life);

        const double k = std::log(2.0) / n_half;
        const double earned_thresh =
            t_min + delta_t_explore * (1.0 - std::exp(-k * num_data_points));

        const double num_atoms = std::max(
            1.0, static_cast<double>(atoms_config.atoms_mov.type.size()));
        const double adaptive_A = early_params._adaptive_A;
        const double adaptive_floor = early_params._adaptive_floor;
        const double physical_limit =
            std::max(adaptive_floor, adaptive_A / std::sqrt(num_atoms));

        trust.threshold = std::min(earned_thresh, physical_limit);

    } else {
        trust.threshold = early_params._threshold;
    }
    // Now get the actual distance
    switch (early_params._dist_metric) {
        case DistanceMetricType::MAX_1D_LOG: {
            distance.dist_max1Dlog(R_new, R_all, atoms_config, dist);
            trust.threshold = fabs(log(ratio_at_limit));
            break;
        }
        case DistanceMetricType::EMD: {
            distance.dist_emd(R_new, R_all, atoms_config, dist);
            break;
        }
        case DistanceMetricType::RMSD: {
            distance.dist_rmsd(R_new, R_all, atoms_config, dist);
            break;
        }
        default:
            throw("Shouldn't be here");
    }
    if (!otgpd_search_ &&
        (early_params._dist_metric == DistanceMetricType::EMD ||
         early_params._dist_metric == DistanceMetricType::RMSD)) {
        trust.threshold = modelAgreementTrustDistance(
            trust.threshold, shortestKernelLengthScale(), model_force_error_,
            model_force_scale_, model_energy_error_, model_energy_scale_);
    }
    trust.distance = dist.minCoeff();
    return trust;
}

bool AtomicDimer::isInterAtomicDistanceTooBig(const gpr::Coord& R_new,
                                              const gpr::Coord& R_all,
                                              gpr::Index_t& num_es1)
{
    const InterAtomicTrustDistance trust =
        evaluateInterAtomicTrustDistance(R_new, R_all);
    // The max-1D-log phase stops when the interatomic ratio reaches
    // ratio_at_limit. The trusted set is the open interval
    // |log(r_im/r_nearobs)| < |log(ratio_at_limit)|, so equality is already
    // outside it. EMD and RMSD stop only when the midpoint is more than
    // the displacement cap, and a non-finite distance keeps that strict
    // comparison (+inf is not greater than +inf).
    const bool ratio_limit_reached =
        early_params._dist_metric == DistanceMetricType::MAX_1D_LOG &&
        trust.distance == trust.threshold && std::isfinite(trust.threshold);
    const bool res = trust.distance > trust.threshold || ratio_limit_reached;

    if (res) {
        ++num_es1;
    }

    log_man << "NOTE: got " << trust.distance << " compared to "
            << trust.threshold << ".\n";
    return res;
}

bool AtomicDimer::projectInterAtomicTrustBoundary(const gpr::Coord& R_current,
                                                  const gpr::Coord& R_trial,
                                                  const gpr::Coord& R_all,
                                                  gpr::Coord& R_projected) const
{
    const InterAtomicTrustDistance trial_trust =
        evaluateInterAtomicTrustDistance(R_trial, R_all);
    if (!std::isfinite(trial_trust.distance) ||
        !(trial_trust.distance > trial_trust.threshold)) {
        R_projected = R_trial;
        return false;
    }

    const InterAtomicTrustDistance current_trust =
        evaluateInterAtomicTrustDistance(R_current, R_all);
    if (!std::isfinite(current_trust.distance) ||
        current_trust.distance > current_trust.threshold) {
        R_projected = R_current;
        return false;
    }

    gpr::TrustRadius trust_policy;
    trust_policy.setTrainingData(R_all);
    trust_policy.setAtomsConfiguration(atoms_config);
    trust_policy.setDistanceMetric(early_params._dist_metric);
    const Eigen::VectorXd current = R_current.row(0).transpose();
    const Eigen::VectorXd trial = R_trial.row(0).transpose();
    Eigen::VectorXd projected;
    if (!trust_policy.projectLineToTrustBoundary(
            current, trial, trial_trust.threshold, projected)) {
        R_projected = R_current;
        return false;
    }
    R_projected.resize(1, projected.size());
    R_projected.row(0) = projected.transpose();
    return true;
}

gpr::Index_t AtomicDimer::getNumEvaluations()
{
    // The accurate evaluations this search paid. The row count of
    // ~all_obs~ is not that number: an attached session GP hands over a
    // deduplicated set, and near-duplicate acquisitions coalesce into
    // existing rows, so ~rows - N_obs_init~ went negative in the escape
    // log (4294967277 image evaluations).
    return num_of_gen_potential_calls;
}

void AtomicDimer::checkIfMaxIterReachedAndPrintWarning(
    const gpr::Index_t iter_counter, const gpr::Index_t iter_limit,
    const std::string& message)
{
    // Call sites pass the post-loop counter of a `for (i = 0; i < limit;
    // ++i)` loop: exhaustion leaves it AT the limit, a final-iteration
    // convergence break leaves it at limit - 1.
    if (iter_counter == iter_limit) {
        log_man << "WARNING: Maximum number of iterations " << iter_counter
                << " is reached during the " << message << ".\n";
    }
}

void AtomicDimer::defineStartPath(
    const gpr::Coord& R_latest_conv, const gpr::Coord& orient_latest_conv,
    const gpr::Coord& orient_init_gpr, const gpr::Index_t outer_iter_idx,
    gpr::Coord& R_previous, gpr::Coord& orient_previous,
    gpr::Observation& middle_point, gpr::Coord& orient)
{
    if (outer_iter_idx < num_bigiter_initloc) {
        middle_point.R = middle_point_init.R;
        orient = orient_init_gpr;
        log_man << "Started relaxation phase from the initial location.\n";
        return;
    }

    const bool has_latest_converged_dimer = R_latest_conv.size() != 0;
    const bool has_stored_stop_point = R_previous.size() != 0;

    if (has_stored_stop_point) {
        middle_point.R = R_previous;
        orient = orient_previous;
        log_man << "Started relaxation phase from the stored stop point.\n";
        R_previous.resize(0, 0);
        orient_previous.resize(0, 0);
    } else if (has_latest_converged_dimer) {
        middle_point.R = R_latest_conv;
        orient = orient_latest_conv;
        log_man << "Started relaxation phase from the latest converged "
                   "dimer.\n";
    } else {
        middle_point.R = middle_point_init.R;
        orient = orient_init_gpr;
        log_man << "Started relaxation phase from the initial location.\n";
    }
}

std::optional<double> AtomicDimer::performSellaInternalRelaxationWithGPR(
    const double stop_dimer_gp, gpr::Observation& middle_point,
    gpr::Coord& orient, gpr::Coord& R_previous, gpr::Coord& orient_previous,
    gpr::Coord& R_new, gpr::Index_t& num_esmax, gpr::Index_t& num_es1,
    const size_t& outer_iter_idx, bool& require_midpoint_oracle,
    DimerSurrogateActionCertificate* action_sink, bool stop_after_first_action)
{
    const Eigen::Index dof = middle_point.R.cols();
    if (middle_point.R.rows() != 1 || dof < 3 || dof % 3 != 0 ||
        !middle_point.R.allFinite() || gpr_model == nullptr)
        return std::nullopt;

    gpr::LBFGSInfo rot_info;
    gpr::LBFGSInfo trans_info;
    rot_info.clear();
    rot_info.num_cg_iter = dof;
    rot_info.num_lbfgs_iter = dof;
    resetTranslationHistory(trans_info);
    trans_info.num_cg_iter = dof;
    trans_info.num_lbfgs_iter = dof;

    const auto record_first_action =
        [&](DimerSurrogateActionTermination termination,
            double action_curvature,
            DimerProposalGlobalizationAction proposal_action,
            DimerResidualGlobalizationAction residual_action,
            const gpr::Coord& action_positions) {
            if (action_sink == nullptr || action_sink->valid) return;
            action_sink->termination = termination;
            action_sink->proposal_action = proposal_action;
            action_sink->residual_action = residual_action;
            action_sink->mode = orient;
            action_sink->trial_positions = action_positions;
            action_sink->curvature = action_curvature;
            action_sink->rotation_tolerance = stop_citeria_gpr.angle_rotation;
            action_sink->force_norm = convergence_force_norm;
            action_sink->valid =
                termination != DimerSurrogateActionTermination::Uncertifiable &&
                action_positions.rows() == 1 &&
                action_positions.cols() == dof && action_positions.allFinite();
        };

    const auto refresh_surrogate_mode = [&]() -> double {
        gpr::Observation rot_obs;
        rot_obs.R = middle_point.R;
        if (orient.rows() == 1 && orient.cols() == dof && orient.allFinite() &&
            orient.norm() > 0.0) {
            gpr::Coord img1;
            updateLocation(orient, middle_point.R, img1);
            gpr::field::appendRows(rot_obs.R, img1);
        } else {
            gpr::Coord fallback_orient = gpr::Coord::Zero(1, dof);
            fallback_orient(0, 0) = 1.0;
            orient = fallback_orient;
            gpr::Coord img1;
            updateLocation(orient, middle_point.R, img1);
            gpr::field::appendRows(rot_obs.R, img1);
        }
        calculateApproximatePotential(rot_obs);
        return performSurrogateRotation(middle_point, rot_obs, orient,
                                        rot_info);
    };

    gpr::Observation approx_obs;
    approx_obs.R = middle_point.R;
    calculateApproximatePotential(approx_obs);
    double force_now =
        forceNormForConvergence(middle_point.R.row(0), approx_obs.G.row(0));

    if (force_now < stop_dimer_gp) {
        const double curvature = refresh_surrogate_mode();
        R_new = middle_point.R;
        record_first_action(
            DimerSurrogateActionTermination::ForceConverged, curvature,
            DimerProposalGlobalizationAction::AcceptTrustedTrial,
            DimerResidualGlobalizationAction::AcceptTrial, middle_point.R);
        R_previous = middle_point.R;
        orient_previous = orient;
        if (debug_level == DEBUG_L2) writeLatticeData(middle_point);
        writeTraceFrame(middle_point, "outer_loop", outer_iter_idx);
        if (std::isfinite(curvature)) latest_mode_curvature_ = curvature;
        return curvature;
    }

    auto& client = saddleClient();
    const Eigen::Index n_atoms = dof / 3;
    const Eigen::VectorXd masses =
        gpr::optim::movingAtomicMasses(atoms_config, n_atoms);
    const Eigen::VectorXd start = middle_point.R.row(0).transpose();
    double seed_curvature = std::numeric_limits<double>::quiet_NaN();
    if (!gpr_model->hasAnalyticMeanHessianAt(middle_point.R)) {
        seed_curvature = refresh_surrogate_mode();
    }
    Eigen::VectorXd mode_seed;
    const Eigen::VectorXd* mode_seed_ptr = nullptr;
    if (orient.rows() == 1 && orient.cols() == dof && orient.allFinite() &&
        orient.norm() > 0.0) {
        mode_seed = orient.row(0).transpose();
        mode_seed_ptr = &mode_seed;
    }
    const double session_tol = std::max(stop_dimer_gp, 1e-12);
    gpr::neb::RgSellaSaddle session;
    if (!bindOrderOneSellaSession(session, client, n_atoms, start, masses,
                                  session_tol, mode_seed_ptr, seed_curvature))
        return std::nullopt;

    const double local_force_tolerance =
        std::isfinite(last_certificate_force_target_) &&
                std::isfinite(configured_force_criterion_)
            ? std::max(stop_citeria_dimer.force, configured_force_criterion_)
            : stop_citeria_dimer.force;
    const double per_step_atom_cap =
        std::isfinite(transition_param.max_step_length) &&
                transition_param.max_step_length > 0.0
            ? std::clamp(transition_param.max_step_length, 0.05, 0.2)
            : 0.1;
    const double start_force = force_now;
    const double wall_force_ceiling = std::max(5.0 * start_force, 2.0);
    gpr::Coord best_inner_R = middle_point.R;
    double best_inner_force = force_now;
    bool has_inner_progress = false;

    gpr::Coord R_cycle_preceding;
    gpr::Coord orient_cycle_preceding;
    double force_cycle_preceding = std::numeric_limits<double>::infinity();
    DimerWalkRecurrence recurrence;
    double curvature = std::isfinite(seed_curvature)
                           ? seed_curvature
                           : (std::isfinite(latest_mode_curvature_)
                                  ? latest_mode_curvature_
                                  : std::numeric_limits<double>::quiet_NaN());
    bool rotated_at_final = false;

    for (gpr::Index_t inner_iter = 0;
         gpr::iterationAllowedByLimit(inner_iter, max_iter_new_pairs.inner);
         ++inner_iter) {
        requireWallClock();
        if (inner_iter > 0 && force_now < stop_dimer_gp) {
            curvature = refresh_surrogate_mode();
            rotated_at_final = true;
            R_new = middle_point.R;
            record_first_action(
                DimerSurrogateActionTermination::ForceConverged, curvature,
                DimerProposalGlobalizationAction::AcceptTrustedTrial,
                DimerResidualGlobalizationAction::AcceptTrial, middle_point.R);
            R_previous = middle_point.R;
            orient_previous = orient;
            log_man << "Stopped Sella relaxation phase: GP surrogate force "
                       "criterion met after "
                    << inner_iter + 1 << " inner iterations (" << force_now
                    << " < " << stop_dimer_gp << ").\n";
            break;
        }

        if (max_iter_new_pairs.inner > 0 &&
            inner_iter == max_iter_new_pairs.inner - 1) {
            record_first_action(
                DimerSurrogateActionTermination::IterationBudget,
                std::numeric_limits<double>::quiet_NaN(),
                DimerProposalGlobalizationAction::OracleTrustedTrial,
                DimerResidualGlobalizationAction::OracleTrustedTrial,
                middle_point.R);
            if (!assume_many_iterations) {
                R_previous = middle_point.R;
                orient_previous = orient;
            }
            log_man << "Stopped Sella relaxation phase: maximum number of "
                       "inner iterations "
                    << inner_iter + 1 << " reached.\n";
            ++num_esmax;
            break;
        }

        gpr_rgsaddle_report_t report{};
        R_new.resize(1, dof);
        if (!session.step(&AtomicDimer::orderOneSurface, this, report) ||
            !session.position(R_new.data()) || !R_new.allFinite()) {
            log_man << "Stopped Sella relaxation phase: session step failed or "
                       "returned non-finite coordinates after "
                    << inner_iter + 1 << " inner iterations.\n";
            if (!assume_many_iterations) {
                R_previous = middle_point.R;
                orient_previous = orient;
            }
            ++num_esmax;
            break;
        }

        if (updateActiveFrozenAtoms(R_new, rot_info, trans_info)) {
            log_man << "updateActiveFrozenAtoms\n";
            optimized_all_obs_revision_ = kUnoptimizedObservationRevision;
            optimizeGPRModel();
            middle_point.R = R_new;
            R_previous = middle_point.R;
            orient_previous = orient;
            break;
        }

        // Bound any single internal-coordinate step in Cartesian per-atom norm
        // before applying the measured trust sphere so a stiff bond or soft
        // dihedral cannot launch outside the GP training footprint.
        bool step_damped = false;
        double max_atom_disp = 0.0;
        for (Eigen::Index a = 0; a < n_atoms; ++a) {
            const Eigen::Vector3d delta_a =
                (R_new.block<1, 3>(0, 3 * a) -
                 middle_point.R.block<1, 3>(0, 3 * a))
                    .transpose();
            max_atom_disp = std::max(max_atom_disp, delta_a.norm());
        }
        if (max_atom_disp > per_step_atom_cap) {
            const double scale = per_step_atom_cap / max_atom_disp;
            R_new = middle_point.R + scale * (R_new - middle_point.R);
            step_damped = true;
        }

        // RgSellaSaddle owns its internal geometry state; if the measured
        // trust radius or atom cap clips R_new, stop this inner phase at the
        // clipped geometry rather than continuing from the unclipped session.
        const bool measured_boundary =
            limitMeasuredTrial(middle_point.R, R_new) || step_damped;

        approx_obs.R = R_new;
        calculateApproximatePotential(approx_obs);
        const double trial_force =
            forceNormForConvergence(R_new.row(0), approx_obs.G.row(0));
        if (!std::isfinite(trial_force) || trial_force > wall_force_ceiling) {
            log_man << "Stopped Sella relaxation phase after " << inner_iter + 1
                    << " inner iterations: surrogate force rose to "
                    << trial_force << " (ceiling " << wall_force_ceiling
                    << ").\n";
            if (inner_iter == 0 && !has_inner_progress) {
                return std::nullopt;
            }
            if (has_inner_progress) {
                middle_point.R = best_inner_R;
                R_new = best_inner_R;
            }
            curvature = refresh_surrogate_mode();
            rotated_at_final = true;
            R_previous = middle_point.R;
            orient_previous = orient;
            require_midpoint_oracle = true;
            record_first_action(
                DimerSurrogateActionTermination::MeasuredTrustBoundary,
                curvature,
                DimerProposalGlobalizationAction::OracleTrustedTrial,
                DimerResidualGlobalizationAction::OracleTrustedTrial,
                middle_point.R);
            break;
        }

        {
            const gpr::Coord* preceding_ptr =
                (R_cycle_preceding.size() != 0) ? &R_cycle_preceding : nullptr;
            const DimerRelaxationCycleCertificate cycle =
                certifyDimerRelaxationCycle(middle_point.R, R_new,
                                            preceding_ptr, force_now,
                                            force_cycle_preceding);
            if (cycle.terminate) {
                if (!cycle.retain_current) {
                    middle_point.R = R_cycle_preceding;
                    orient = orient_cycle_preceding;
                }
                curvature = refresh_surrogate_mode();
                rotated_at_final = true;
                record_first_action(
                    DimerSurrogateActionTermination::GeometryCycle, curvature,
                    DimerProposalGlobalizationAction::AcceptTrustedTrial,
                    DimerResidualGlobalizationAction::AcceptTrial,
                    middle_point.R);
                R_previous = middle_point.R;
                orient_previous = orient;
                break;
            }
            if (recurrence.circulates(middle_point.R, orient, force_now,
                                      curvature)) {
                const DimerWalkPoint& lowest = recurrence.lowest();
                middle_point.R = lowest.positions;
                orient = lowest.orientation;
                curvature = refresh_surrogate_mode();
                rotated_at_final = true;
                record_first_action(
                    DimerSurrogateActionTermination::GeometryCycle, curvature,
                    DimerProposalGlobalizationAction::AcceptTrustedTrial,
                    DimerResidualGlobalizationAction::AcceptTrial,
                    middle_point.R);
                R_previous = middle_point.R;
                orient_previous = orient;
                require_midpoint_oracle = true;
                break;
            }
        }

        const gpr::Coord& es_reference = all_obs.R;
        if (isInterAtomicDistanceTooBig(R_new, es_reference, num_es1)) {
            gpr::Coord R_projected;
            if (projectInterAtomicTrustBoundary(middle_point.R, R_new,
                                                es_reference, R_projected)) {
                middle_point.R = R_projected;
            }
            curvature = refresh_surrogate_mode();
            rotated_at_final = true;
            R_previous = middle_point.R;
            orient_previous = orient;
            record_first_action(
                DimerSurrogateActionTermination::InteratomicTrustBoundary,
                curvature, DimerProposalGlobalizationAction::OracleTrustedTrial,
                DimerResidualGlobalizationAction::OracleTrustedTrial,
                middle_point.R);
            log_man << "Stopped Sella relaxation phase after " << inner_iter + 1
                    << " inner iterations: inter-atomic distance trust "
                       "boundary reached.\n";
            break;
        }

        variance_probe_scratch_.R = R_new;
        calculateApproximateVariance(variance_probe_scratch_);
        const double proposed_force_variance =
            maxPredictiveForceVariance(variance_probe_scratch_.G,
                                       convergence_force_norm) *
            trial_variance_calibration_;
        const double posterior_action_force_scale =
            dimerPosteriorActionForceScale(force_now, stop_citeria_dimer.force);
        const bool boundary_requests_oracle = measuredRadiusClipRequestsOracle(
            measured_boundary, proposed_force_variance,
            posterior_action_force_scale);
        const double step_curvature =
            std::isfinite(curvature) ? curvature : -1.0;
        const DimerProposalGlobalizationAction proposal_action =
            boundary_requests_oracle
                ? DimerProposalGlobalizationAction::OracleTrustedTrial
                : selectDimerProposalGlobalizationAction(
                      step_curvature, force_now, local_force_tolerance,
                      proposed_force_variance, posterior_action_force_scale);

        if (proposal_action ==
            DimerProposalGlobalizationAction::OracleTrustedTrial) {
            middle_point.R = R_new;
            curvature = refresh_surrogate_mode();
            rotated_at_final = true;
            R_previous = R_new;
            orient_previous = orient;
            require_midpoint_oracle = true;
            last_trial_force_variance_ = proposed_force_variance;
            record_first_action(
                boundary_requests_oracle
                    ? DimerSurrogateActionTermination::MeasuredTrustBoundary
                    : DimerSurrogateActionTermination::Continue,
                curvature, proposal_action,
                DimerResidualGlobalizationAction::OracleTrustedTrial, R_new);
            break;
        }

        R_cycle_preceding = middle_point.R;
        orient_cycle_preceding = orient;
        force_cycle_preceding = force_now;
        middle_point.R = R_new;
        force_now = trial_force;
        if (trial_force < best_inner_force) {
            best_inner_force = trial_force;
            best_inner_R = R_new;
            has_inner_progress = true;
        }

        if (measured_boundary) {
            curvature = refresh_surrogate_mode();
            rotated_at_final = true;
            R_previous = middle_point.R;
            orient_previous = orient;
            record_first_action(
                DimerSurrogateActionTermination::MeasuredTrustBoundary,
                curvature, proposal_action,
                DimerResidualGlobalizationAction::AcceptTrial, middle_point.R);
            break;
        }

        if (action_sink != nullptr && !action_sink->valid) {
            curvature = refresh_surrogate_mode();
            record_first_action(DimerSurrogateActionTermination::Continue,
                                curvature, proposal_action,
                                DimerResidualGlobalizationAction::AcceptTrial,
                                R_new);
        }

        if (report.status == RGSADDLE_STATUS_CONVERGED) {
            R_previous = middle_point.R;
            orient_previous = orient;
            break;
        }

        if (stop_after_first_action) break;

        if (debug_level == DEBUG_L3) writeLatticeData(middle_point);
        writeTraceFrame(middle_point, "inner_loop", inner_iter);
    }

    if (!rotated_at_final) curvature = refresh_surrogate_mode();
    if (debug_level == DEBUG_L2) writeLatticeData(middle_point);
    writeTraceFrame(middle_point, "outer_loop", outer_iter_idx);
    if (std::isfinite(curvature)) latest_mode_curvature_ = curvature;
    return curvature;
}

double AtomicDimer::performRotationAndTranslationWithGPR(
    const double stop_dimer_gp, gpr::Observation& middle_point,
    gpr::Coord& orient, gpr::Coord& R_latest_conv, gpr::Coord& R_previous,
    gpr::Coord& orient_latest_conv, gpr::Coord& orient_previous,
    gpr::Coord& R_new, gpr::Index_t& num_esmax, gpr::Index_t& num_es1,
    const size_t& outer_iter_idx, bool& require_midpoint_oracle,
    DimerSurrogateActionCertificate* first_action, bool stop_after_first_action,
    const gpr::Observation* measured_reference)
{
    LocalPotentialReference local_reference;
    local_reference.measured = measured_reference;
    struct RestoreReference {
        LocalPotentialReference*& slot;
        LocalPotentialReference* previous;
        ~RestoreReference()
        {
            slot = previous;
        }
    } restore{local_potential_reference_, local_potential_reference_};
    local_potential_reference_ =
        measured_reference ? &local_reference : nullptr;
    (void)outer_iter_idx;
    (void)R_latest_conv;
    (void)orient_latest_conv;
    //    gpr::LBFGSInfo rot_info;               // Information on rotation
    //    gpr::LBFGSInfo trans_info;           // Information on translation
    gpr::LBFGSInfo rot_info;
    gpr::LBFGSInfo trans_info;
    gpr::Observation approx_obs;
    gpr::Coord temp;
    gpr::Index_t inner_iter;
    double curvature = 0.;
    require_midpoint_oracle = false;
    DimerSurrogateActionCertificate* action_sink = first_action;
    if (action_sink == nullptr && outer_iter_idx == 0)
        action_sink = &first_surrogate_action_;
    if (action_sink != nullptr) *action_sink = {};
    if (use_sella_internal_) {
        if (const auto sella_curvature = performSellaInternalRelaxationWithGPR(
                stop_dimer_gp, middle_point, orient, R_previous,
                orient_previous, R_new, num_esmax, num_es1, outer_iter_idx,
                require_midpoint_oracle, action_sink, stop_after_first_action))
            return *sella_curvature;
    }
    const auto record_first_action =
        [&](DimerSurrogateActionTermination termination,
            double action_curvature,
            DimerProposalGlobalizationAction proposal_action,
            DimerResidualGlobalizationAction residual_action,
            const gpr::Coord& action_positions) {
            if (action_sink == nullptr || action_sink->valid) return;
            action_sink->termination = termination;
            action_sink->proposal_action = proposal_action;
            action_sink->residual_action = residual_action;
            action_sink->mode = orient;
            action_sink->trial_positions = action_positions;
            action_sink->curvature = action_curvature;
            action_sink->rotation_tolerance = stop_citeria_gpr.angle_rotation;
            action_sink->force_norm = convergence_force_norm;
            action_sink->valid =
                termination != DimerSurrogateActionTermination::Uncertifiable &&
                action_positions.rows() == 1 &&
                action_positions.cols() == middle_point.R.cols() &&
                action_positions.cols() > 0 && action_positions.allFinite();
        };

    rot_info.clear();
    rot_info.num_cg_iter = middle_point.R.cols();
    rot_info.num_lbfgs_iter = middle_point.R.cols();

    resetTranslationHistory(trans_info);
    trans_info.num_cg_iter = middle_point.R.cols();
    trans_info.num_lbfgs_iter = middle_point.R.cols();

    // Preceding accepted geometry for the period-two cycle certificate.
    // Empty until the first step is accepted; force scale uses the configured
    // dimer convergence norm, matching the surrogate force stop criterion.
    gpr::Coord R_cycle_preceding;
    gpr::Coord orient_cycle_preceding;
    double force_cycle_preceding = std::numeric_limits<double>::infinity();
    bool translation_restarted_at_current_point = false;
    gpr::Coord previous_inner_step;
    double previous_inner_curvature = std::numeric_limits<double>::quiet_NaN();
    DimerWalkRecurrence recurrence;

    // A stationary-curvature target tightens final force acceptance within
    // the local root basin. Its smaller value does not turn local steps
    // into unrestricted global proposals. Posterior resolution still uses
    // the live force and the tightened target below.
    const double local_force_tolerance =
        std::isfinite(last_certificate_force_target_) &&
                std::isfinite(configured_force_criterion_)
            ? std::max(stop_citeria_dimer.force, configured_force_criterion_)
            : stop_citeria_dimer.force;

    for (inner_iter = 0;
         gpr::iterationAllowedByLimit(inner_iter, max_iter_new_pairs.inner);
         ++inner_iter) {
        requireWallClock();
        log_man << " Inner relaxation iteration: " << inner_iter << "\n";

        // Calculate approximated energy and gradient at the middle point
        // and image 1 of the dimer
        approx_obs.R = middle_point.R;
        updateLocation(orient, middle_point.R, temp);
        gpr::field::appendRows(approx_obs.R, temp);
        calculateApproximatePotential(approx_obs);

        const double force_now =
            forceNormForConvergence(middle_point.R.row(0), approx_obs.G.row(0));

        // Force convergence fixes the midpoint, but its terminal stencil
        // still needs the mode of the fitted surrogate at these coordinates.
        if (force_now < stop_dimer_gp) {
            curvature = performSurrogateRotation(middle_point, approx_obs,
                                                 orient, rot_info);
            R_new = middle_point.R;
            record_first_action(
                DimerSurrogateActionTermination::ForceConverged, curvature,
                DimerProposalGlobalizationAction::AcceptTrustedTrial,
                DimerResidualGlobalizationAction::AcceptTrial, middle_point.R);
            R_previous = middle_point.R;
            orient_previous = orient;
            log_man
                << "Stopped relaxation phase: GP surrogate force "
                   "criterion met after "
                << inner_iter + 1 << " inner iterations (surrogate force "
                << force_now << " < " << stop_dimer_gp
                << ", raw surrogate gradient norm "
                << approx_obs.G.row(0).norm() << ", divisor "
                << divisor_stop_criteria_gpr << ", T_dimer "
                << stop_citeria_dimer.force
                << "; residual vs midpoint's true gradient "
                << ((middle_point.G.rows() > 0 &&
                     middle_point.G.cols() == approx_obs.G.cols())
                        ? (approx_obs.G.row(0) - middle_point.G.row(0)).norm()
                        : std::numeric_limits<double>::quiet_NaN())
                << ", rows " << all_obs.R.rows() << ", sigma2 "
                << gpr_model->getSigma2() << ", mag2 "
                << gpr_model->getSexpAtCovarianceFunction().getMagnSigma2()
                << ", ls "
                << gpr_model->getSexpAtCovarianceFunction()
                       .getLengthScaleRef()
                       .minCoeff()
                << ".."
                << gpr_model->getSexpAtCovarianceFunction()
                       .getLengthScaleRef()
                       .maxCoeff()
                << ", E_zero "
                << (E_zero_level.size() > 0 ? E_zero_level(0, 0) : 0.0)
                << ", E_mid "
                << (middle_point.E.size() > 0 ? middle_point.E(0, 0) : 0.0)
                << ", E_all_mean "
                << (all_obs.E.size() > 0 ? all_obs.E.mean() : 0.0) << ").\n";
            break;
        }

        //        E_R_gp.appendScalarAsSlice(approx_obs.E(0, 0));
        //        maxF_R_gp.push_back(middle_point.G.getMaxAbsElt());

        // Stop the relaxation phase if maximum number of inner iterations
        // reached
        if (max_iter_new_pairs.inner > 0 &&
            inner_iter == max_iter_new_pairs.inner - 1) {
            record_first_action(
                DimerSurrogateActionTermination::IterationBudget,
                std::numeric_limits<double>::quiet_NaN(),
                DimerProposalGlobalizationAction::OracleTrustedTrial,
                DimerResidualGlobalizationAction::OracleTrustedTrial,
                middle_point.R);
            if (!assume_many_iterations) {
                R_previous = middle_point.R;
                orient_previous = orient;
            }
            log_man << "Stopped relaxation phase: maximum number of inner "
                       "iterations "
                    << inner_iter + 1 << " reached.\n";
            ++num_esmax;
            break;
        }

        // A failed inverse approximation requests a fresh local quadratic
        // step. Ordinary proposals retain the configured translator.
        if (!translation_restarted_at_current_point ||
            !restartLocalTranslation(middle_point.R, approx_obs.G.topRows(1),
                                     orient, R_new, curvature))
            curvature = performRotationAndTranslationPure(
                middle_point, approx_obs, orient, R_new, rot_info, trans_info);

        // Bail out cleanly on degenerate GP states. A non-finite curvature
        // (e.g. harmonic-no-saddle test fixtures, or a near-singular GP
        // Hessian on tiny training sets) cascades into NaN R_new via the
        // LBFGS rotor/translator, which then hangs the Hungarian-algorithm
        // EMD solve in isInterAtomicDistanceTooBig (std::abs(NaN) < 1e-9
        // is false, so the Kuhn-Munkres `match` lambda never returns true
        // and `delta = min(delta, NaN)` stays NaN forever). Treat as if
        // the relaxation phase reached its iteration cap.
        if (!std::isfinite(curvature) || !R_new.allFinite()) {
            log_man << "Stopped relaxation phase: non-finite curvature ("
                    << curvature
                    << ") or non-finite step from the GP "
                       "surrogate after "
                    << inner_iter + 1 << " inner iterations.\n";
            if (!assume_many_iterations) {
                R_previous = middle_point.R;
                orient_previous = orient;
            }
            ++num_esmax;
            break;
        }

        // Check if new active frozen atoms and update 'atoms_config' and
        // 'atoms_config'
        if (updateActiveFrozenAtoms(R_new, rot_info, trans_info)) {
            log_man << "updateActiveFrozenAtoms\n";
            optimized_all_obs_revision_ = kUnoptimizedObservationRevision;
            optimizeGPRModel();
        }

        // Limit the move if any atom-wise step length is larger than
        // 99 % of 0.5*(1-'ratio_at_limit') times the minimum inter-atomic
        // distance
        bool measured_translation_boundary = false;
        if (limitTranslation(middle_point.R, trans_info, R_new,
                             &measured_translation_boundary)) {
            log_man << "Warning: the step length of inner iteration "
                    << inner_iter + 1 << " limited.\n";
        }
        bool measured_retraction_boundary = false;
        if (retractTranslation(middle_point.R, R_new,
                               &measured_retraction_boundary)) {
            log_man << "Retracted the inner trial onto the linearized "
                       "internal-coordinate chart.\n";
        } else if (middle_point.R.cols() >= 6) {
            R_new = middle_point.R;
            if (!assume_many_iterations) {
                R_previous = middle_point.R;
                orient_previous = orient;
            }
            log_man << "Stopped the relaxation phase after " << inner_iter + 1
                    << " inner iterations: internal-coordinate retraction "
                       "failed; rejected the Cartesian trial.\n";
            break;
        }

        // Condition-driven cycle terminality: if the deterministic
        // relaxation map returns to the current geometry (period-one) or
        // the preceding geometry (period-two) at coordinate resolution,
        // stop and hand the lower-force cycle member to the outer oracle.
        {
            const gpr::Coord* preceding_ptr =
                (R_cycle_preceding.size() != 0) ? &R_cycle_preceding : nullptr;
            const DimerRelaxationCycleCertificate cycle =
                certifyDimerRelaxationCycle(middle_point.R, R_new,
                                            preceding_ptr, force_now,
                                            force_cycle_preceding);
            if (cycle.terminate) {
                if (!cycle.retain_current) {
                    middle_point.R = R_cycle_preceding;
                    orient = orient_cycle_preceding;
                }
                record_first_action(
                    DimerSurrogateActionTermination::GeometryCycle, curvature,
                    DimerProposalGlobalizationAction::AcceptTrustedTrial,
                    DimerResidualGlobalizationAction::AcceptTrial,
                    middle_point.R);
                R_previous = middle_point.R;
                orient_previous = orient;
                log_man << "Stopped the relaxation phase after "
                        << inner_iter + 1
                        << " inner iterations: condition-driven dimer map "
                           "returned to a "
                        << (cycle.kind == DimerRelaxationCycleKind::PeriodOne
                                ? "period-one"
                                : "period-two")
                        << " geometry cycle; retained lower-force member for "
                           "oracle acquisition.\n";
                break;
            }
            const gpr::Coord inner_step = R_new - middle_point.R;
            if (previous_inner_step.size() != 0 &&
                repeatedProjectedTrustStep(inner_step, curvature,
                                           previous_inner_step,
                                           previous_inner_curvature)) {
                record_first_action(
                    DimerSurrogateActionTermination::GeometryCycle, curvature,
                    DimerProposalGlobalizationAction::AcceptTrustedTrial,
                    DimerResidualGlobalizationAction::AcceptTrial,
                    middle_point.R);
                R_previous = middle_point.R;
                orient_previous = orient;
                log_man << "Stopped the relaxation phase after "
                        << inner_iter + 1
                        << " inner iterations: the projected trust step "
                           "repeated at the stable-basis cutoff.\n";
                break;
            }
            previous_inner_step = inner_step;
            previous_inner_curvature = curvature;
            if (recurrence.circulates(middle_point.R, orient, force_now,
                                      curvature)) {
                const DimerWalkPoint& lowest = recurrence.lowest();
                middle_point.R = lowest.positions;
                orient = lowest.orientation;
                curvature = lowest.curvature;
                record_first_action(
                    DimerSurrogateActionTermination::GeometryCycle, curvature,
                    DimerProposalGlobalizationAction::AcceptTrustedTrial,
                    DimerResidualGlobalizationAction::AcceptTrial,
                    middle_point.R);
                R_previous = middle_point.R;
                orient_previous = orient;
                // This surrogate leads the walk nowhere else. Only a
                // measurement changes it.
                require_midpoint_oracle = true;
                log_man << "Stopped the relaxation phase after "
                        << inner_iter + 1
                        << " inner iterations: the walk circulates (path "
                        << recurrence.path() << " over a distance of "
                        << recurrence.distance()
                        << "); retained its lowest-force point for oracle "
                           "acquisition.\n";
                break;
            }
        }

        // STOPPING CRITERION FOR INTER-ATOMIC DISTANCES
        // reject the step and stop the relaxation phase if the following
        // does not hold:
        // there is an observed data point so that all inter-atomic distances
        // of the current image are more than 'ratio_at_limit' (by default 2/3)
        // but less than 1/'ratio_at_limit' (3/2) times the corresponding
        // inter-atomic distance of the observed data point, i.e.,
        // |log(r_im/r_nearobs)| < |log(ratio_at_limit)| ( = |log(2/3)| = 0.4055
        // )
        // Measure the early-stop EMD distance against the observations
        // that existed when the burst started, not the growing all_obs.
        // The dimer appends every probe to all_obs, so checking against
        // the full set lets a run-away ratchet outward -- each probe is
        // ~es_threshold from the dimer's own previous probe and never
        // from a fixed reference. Slicing to the first N_obs_init rows
        // pins the bound to the pre-burst data so a dephased burst that
        // walks off the reaction path is caught.
        // The trusted region is every observed geometry: the dimer's own
        // measurements extend it. Measured against the seed rows alone,
        // a start placed by a loose band sat past the boundary of a
        // region that never grew, every step projected back onto the
        // same measured point, and the admission rejected it 925 times
        // (Birkholz 05_cpht, 06_cycbut, 09_dfcp at the 500-phase cap).
        const gpr::Coord& es_reference = all_obs.R;
        if (isInterAtomicDistanceTooBig(R_new, es_reference, num_es1)) {
            gpr::Coord R_projected;
            if (projectInterAtomicTrustBoundary(middle_point.R, R_new,
                                                es_reference, R_projected)) {
                middle_point.R = R_projected;
                const InterAtomicTrustDistance projected_trust =
                    evaluateInterAtomicTrustDistance(middle_point.R,
                                                     es_reference);
                log_man << "Projected relaxation step to inter-atomic trust "
                           "boundary: got "
                        << projected_trust.distance << " compared to "
                        << projected_trust.threshold << ".\n";
            }
            R_previous = middle_point.R;
            orient_previous = orient;
            record_first_action(
                DimerSurrogateActionTermination::InteratomicTrustBoundary,
                curvature, DimerProposalGlobalizationAction::OracleTrustedTrial,
                DimerResidualGlobalizationAction::OracleTrustedTrial,
                middle_point.R);
            log_man << "Stopped the relaxation phase after " << inner_iter + 1
                    << " inner iterations: inter-atomic distance changes too"
                       " much compared to 'nearest' observed data point.\n";
            break;
        }

        // Posterior force resolution globalizes the saddle search away from
        // the local root basin. Inside the live convergence tolerance,
        // residual descent supplies the stronger local certificate. An
        // under-resolved endpoint becomes the next oracle target.
        const auto translated_force_residual = [&](const auto& gradient_row) {
            gpr::Coord force(1, gradient_row.size());
            force.row(0) = -gradient_row;
            gpr::Coord translated_force;
            dimer::Dimer progress_dimer(dimer_sep, is_subsystem(atoms_config));
            progress_dimer.translateForce(force, orient, translated_force);
            return translated_force.norm();
        };
        const double current_residual =
            approx_obs.G.rows() > 0 &&
                    approx_obs.G.cols() == middle_point.R.cols() &&
                    approx_obs.G.row(0).allFinite()
                ? translated_force_residual(approx_obs.G.row(0))
                : std::numeric_limits<double>::infinity();
        variance_probe_scratch_.R = R_new;
        calculateApproximateVariance(variance_probe_scratch_);
        // The walk stops where the posterior force variance reaches the
        // action scale. The last measured trial calibrates that variance:
        // where the model's error at its trial was twice the reported
        // uncertainty, the next walk stops at a quarter of the reported
        // variance (17_claisen: 3-26 boundary steps per phase on a model
        // whose trials measured 0.08-0.10 eV/A of error against a reported
        // uncertainty of 0.03-0.05).
        double proposed_force_variance =
            maxPredictiveForceVariance(variance_probe_scratch_.G,
                                       convergence_force_norm) *
            trial_variance_calibration_;
        const double reported_variance_calibration =
            gpr_model->reportedVarianceCalibrationFactor();
        double latent_force_variance =
            std::isfinite(reported_variance_calibration) &&
                    reported_variance_calibration > 1.0
                ? proposed_force_variance / reported_variance_calibration
                : proposed_force_variance;
        const double posterior_action_force_scale =
            dimerPosteriorActionForceScale(force_now, stop_citeria_dimer.force);
        // Convergence and posterior resolution use the configured physical
        // force norm. The Euclidean translated residual is the smooth merit
        // for line search; it grows with the number of active coordinates.
        // A clip onto the measured-trial radius is an oracle only while
        // the clipped point is unresolved. A resolved clip is a step the
        // model already covers, and measuring it pins the walk on the
        // sphere of the last radius.
        const bool measured_boundary =
            measured_translation_boundary || measured_retraction_boundary;
        const bool boundary_requests_oracle = measuredRadiusClipRequestsOracle(
            measured_boundary, proposed_force_variance,
            posterior_action_force_scale);
        DimerProposalGlobalizationAction proposal_action =
            boundary_requests_oracle
                ? DimerProposalGlobalizationAction::OracleTrustedTrial
                : selectDimerProposalGlobalizationAction(
                      curvature, force_now, local_force_tolerance,
                      proposed_force_variance, posterior_action_force_scale);
        bool have_residual_slope = false;
        bool transverse_instability = false;
        double residual_slope = std::numeric_limits<double>::quiet_NaN();
        const auto proposal_residual_slope = [&]() {
            if (have_residual_slope) return residual_slope;
            have_residual_slope = true;
            // Reflection in the dimer axis preserves the force norm, so
            // d(||F_translated||^2 / 2)/dt = g^T H s. Anchoring the mean
            // gradient leaves its Hessian unchanged.
            const auto slope_start = std::chrono::steady_clock::now();
            Eigen::VectorXd hstep;
            bool have_action = false;
            {
                gpr::ScopedPredictTimer timer;
                const auto hessian =
                    gpr_model->prepareMeanHessian(middle_point.R);
                have_action =
                    hessian &&
                    hessian((R_new - middle_point.R).row(0).transpose(),
                            hstep) &&
                    hstep.size() == middle_point.R.cols() && hstep.allFinite();
                if (have_action) {
                    residual_slope = approx_obs.G.row(0).dot(hstep);
                    if (proposal_action == DimerProposalGlobalizationAction::
                                               SearchLocalResidualDescent &&
                        std::isfinite(residual_slope) &&
                        residual_slope >= 0.0) {
                        // Retained modes propose a subspace; fresh Hessian
                        // actions establish its signs at this geometry. The
                        // translation can mix stable and unstable components
                        // and need not span both negative directions itself.
                        const auto& modes = surrogate_spectrum_.modes;
                        if (modes.rows() == middle_point.R.cols() &&
                            modes.cols() >= 2)
                            transverse_instability =
                                directionsSpanTwoNegativeCurvatures(
                                    hessian, middle_point.R, modes.col(0),
                                    modes.col(1), atoms_config);
                        if (!transverse_instability)
                            transverse_instability =
                                directionsSpanTwoNegativeCurvatures(
                                    hessian, middle_point.R,
                                    orient.row(0).transpose(),
                                    (R_new - middle_point.R).row(0).transpose(),
                                    atoms_config);
                    }
                }
            }
            const double slope_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              slope_start)
                    .count();
            gp_predict_seconds_ += slope_seconds;
            gp_predict_mean_seconds_ += slope_seconds;
            ++gp_predict_calls_;
            ++gp_predict_mean_calls_;
            return residual_slope;
        };
        if (proposal_action ==
            DimerProposalGlobalizationAction::SearchLocalResidualDescent) {
            // A small force can coexist with several unstable modes. The
            // saddle merit controls overshoot while allowing transverse
            // descent whose force residual increases.
            const double slope = proposal_residual_slope();
            if (std::isfinite(slope) && slope >= 0.0 && inner_iter > 0 &&
                !translation_restarted_at_current_point) {
                // A positive inverse approximation can still send the force
                // residual uphill. Resolve the current quadratic model
                // before classifying transverse escape.
                resetTranslationHistory(trans_info);
                trans_info.num_cg_iter = middle_point.R.cols();
                trans_info.num_lbfgs_iter = middle_point.R.cols();
                rot_info.clear();
                translation_restarted_at_current_point = true;
                log_man << "Restarted local dimer translation after "
                           "nonnegative force-residual slope "
                        << slope << ".\n";
                continue;
            }
            if (std::isfinite(slope) && slope >= 0.0 &&
                transverse_instability && approx_obs.E.size() > 0 &&
                std::isfinite(approx_obs.E(0, 0))) {
                const double reference_energy = approx_obs.E(0, 0);
                const auto energy_change = [&](const gpr::Coord& positions) {
                    gpr::Observation candidate;
                    candidate.R = positions;
                    calculateApproximatePotential(candidate);
                    return candidate.E.size() > 0
                               ? candidate.E(0, 0) - reference_energy
                               : std::numeric_limits<double>::infinity();
                };
                auto merit = backtrackDimerSaddleMerit(
                    middle_point.R, R_new, approx_obs.G.topRows(1), orient,
                    curvature, energy_change);
                if (merit.accepted) {
                    const bool shortened =
                        !dimerGeometriesCoincide(R_new, merit.positions);
                    R_new = std::move(merit.positions);
                    if (shortened) {
                        have_residual_slope = false;
                        variance_probe_scratch_.R = R_new;
                        calculateApproximateVariance(variance_probe_scratch_);
                        proposed_force_variance = maxPredictiveForceVariance(
                                                      variance_probe_scratch_.G,
                                                      convergence_force_norm) *
                                                  trial_variance_calibration_;
                        latent_force_variance =
                            std::isfinite(reported_variance_calibration) &&
                                    reported_variance_calibration > 1.0
                                ? proposed_force_variance /
                                      reported_variance_calibration
                                : proposed_force_variance;
                        resetTranslationHistory(trans_info);
                        trans_info.num_cg_iter = middle_point.R.cols();
                        trans_info.num_lbfgs_iter = middle_point.R.cols();
                    }
                    proposal_action =
                        selectDimerProposalGlobalizationAction(
                            curvature, force_now, local_force_tolerance,
                            proposed_force_variance,
                            posterior_action_force_scale) ==
                                DimerProposalGlobalizationAction::
                                    OracleTrustedTrial
                            ? DimerProposalGlobalizationAction::
                                  OracleTrustedTrial
                            : DimerProposalGlobalizationAction::
                                  AcceptTrustedTrial;
                    log_man << "Trusted transverse dimer step satisfies "
                               "saddle merit descent (change="
                            << merit.change
                            << ", evaluations=" << merit.evaluations
                            << ", shortened=" << shortened << ").\n";
                }
            }
        }
        const auto evaluate_residual = [&](const gpr::Coord& positions) {
            gpr::Observation candidate;
            candidate.R = positions;
            calculateApproximatePotential(candidate);
            if (candidate.G.rows() == 0 ||
                candidate.G.cols() != middle_point.R.cols() ||
                !candidate.G.row(0).allFinite())
                return std::numeric_limits<double>::infinity();
            return translated_force_residual(candidate.G.row(0));
        };
        DimerRelaxationBacktrackResult backtrack;
        if (proposal_action ==
                DimerProposalGlobalizationAction::SearchLocalResidualDescent &&
            shouldBacktrackDimerRelaxationForResidualDecrease(
                curvature, current_residual)) {
            backtrack = backtrackDimerRelaxationForResidualDecrease(
                middle_point.R, R_new, current_residual, evaluate_residual);
        }
        DimerResidualGlobalizationAction residual_action =
            selectDimerPosteriorResidualGlobalizationAction(
                proposal_action, curvature, current_residual,
                backtrack.accepted);
        // Contract a residual-descent direction when its endpoint overshoots.
        // A global dimer direction can instead increase the force norm at
        // every positive length, so residual backtracking needs its slope.
        double proposed_residual = std::numeric_limits<double>::infinity();
        if (residual_action == DimerResidualGlobalizationAction::AcceptTrial &&
            std::isfinite(curvature) && curvature < 0.0) {
            gpr::Observation proposed;
            proposed.R = R_new;
            calculateApproximatePotential(proposed);
            if (proposed.G.rows() > 0 &&
                proposed.G.cols() == middle_point.R.cols() &&
                proposed.G.row(0).allFinite())
                proposed_residual =
                    translated_force_residual(proposed.G.row(0));
            if (last_step_descends_measured_negative_ &&
                std::isfinite(proposed_residual)) {
                // Along a measured negative transverse direction the
                // translated force grows with every step by the measured
                // curvature; the descent, not the residual, is the
                // progress, and the trust bound ends the phase.
                log_man << "Trusted step descends along a measured negative "
                           "transverse direction (current="
                        << current_residual
                        << ", proposed=" << proposed_residual << ").\n";
            } else if (shouldTerminateDimerRelaxationForLostProgress(
                           curvature, current_residual, proposed_residual)) {
                const double slope = proposal_residual_slope();
                if (!std::isfinite(slope) ||
                    !std::isfinite(proposed_residual)) {
                    residual_action = resolvedPointKeepsTheSurrogateWalk(
                        DimerResidualGlobalizationAction::OracleTrustedTrial,
                        proposed_force_variance, posterior_action_force_scale);
                } else if (slope < 0.0) {
                    backtrack = backtrackDimerRelaxationForResidualDecrease(
                        middle_point.R,
                        middle_point.R + 0.5 * (R_new - middle_point.R),
                        current_residual, evaluate_residual);
                    residual_action = resolvedPointKeepsTheSurrogateWalk(
                        selectDimerResidualGlobalizationAction(
                            curvature, current_residual, backtrack.accepted),
                        proposed_force_variance, posterior_action_force_scale);
                } else {
                    log_man << "Trusted global dimer step has nonnegative "
                               "force-residual slope "
                            << slope << " (current=" << current_residual
                            << ", proposed=" << proposed_residual << ").\n";
                }
            }
        }
        if (residual_action ==
            DimerResidualGlobalizationAction::AcceptBacktrackedTrial) {
            const bool shortened =
                !dimerGeometriesCoincide(R_new, backtrack.positions);
            R_new = std::move(backtrack.positions);
            if (shortened) {
                // The GP variance need not be monotone on a proposal segment.
                // Resolve the retained geometry against the same action scale.
                variance_probe_scratch_.R = R_new;
                calculateApproximateVariance(variance_probe_scratch_);
                proposed_force_variance =
                    maxPredictiveForceVariance(variance_probe_scratch_.G,
                                               convergence_force_norm) *
                    trial_variance_calibration_;
                latent_force_variance =
                    std::isfinite(reported_variance_calibration) &&
                            reported_variance_calibration > 1.0
                        ? proposed_force_variance /
                              reported_variance_calibration
                        : proposed_force_variance;
                if (selectDimerProposalGlobalizationAction(
                        curvature, force_now, local_force_tolerance,
                        proposed_force_variance,
                        posterior_action_force_scale) ==
                    DimerProposalGlobalizationAction::OracleTrustedTrial)
                    residual_action =
                        DimerResidualGlobalizationAction::OracleTrustedTrial;
                resetTranslationHistory(trans_info);
                trans_info.num_cg_iter = middle_point.R.cols();
                trans_info.num_lbfgs_iter = middle_point.R.cols();
                log_man << "Backtracked trusted GP MMF proposal to strict "
                           "residual descent after "
                        << backtrack.evaluations
                        << " evaluations (current=" << current_residual
                        << ", accepted=" << backtrack.residual << ").\n";
            }
        }
        record_first_action(
            boundary_requests_oracle
                ? DimerSurrogateActionTermination::MeasuredTrustBoundary
                : DimerSurrogateActionTermination::Continue,
            curvature, proposal_action, residual_action, R_new);
        if (residual_action ==
            DimerResidualGlobalizationAction::OracleTrustedTrial) {
            middle_point.R = R_new;
            R_previous = R_new;
            orient_previous = orient;
            require_midpoint_oracle = true;
            last_trial_force_variance_ = proposed_force_variance;
            log_man << "Stopped the relaxation phase after " << inner_iter + 1
                    << " inner iterations: handing the trust-bounded GP MMF "
                       "trial to the true oracle after posterior/residual "
                       "globalization requested measurement (current="
                    << current_residual << ", last=" << backtrack.residual
                    << ", convergence_force=" << force_now
                    << ", curvature=" << curvature
                    << ", force_variance=" << proposed_force_variance
                    << ", latent_force_variance=" << latent_force_variance
                    << ", variance_calibration="
                    << reported_variance_calibration
                    << ", measured_boundary=" << boundary_requests_oracle
                    << ", force_variance_tolerance="
                    << posterior_action_force_scale *
                           posterior_action_force_scale
                    << ", convergence_force_variance_tolerance="
                    << stop_citeria_dimer.force * stop_citeria_dimer.force
                    << ", evaluations=" << backtrack.evaluations << ").\n";
            break;
        }

        // Otherwise accept the step and continue the relaxation
        R_cycle_preceding = middle_point.R;
        orient_cycle_preceding = orient;
        force_cycle_preceding = force_now;
        middle_point.R = R_new;
        translation_restarted_at_current_point = false;

        if (stop_after_first_action) break;

        if (debug_level == DEBUG_L3) writeLatticeData(middle_point);
        writeTraceFrame(middle_point, "inner_loop", inner_iter);
    }
    if (debug_level == DEBUG_L2) writeLatticeData(middle_point);
    writeTraceFrame(middle_point, "outer_loop", outer_iter_idx);

    if (std::isfinite(curvature)) latest_mode_curvature_ = curvature;
    return curvature;
}

DimerSurrogateActionCertificate AtomicDimer::previewFirstSurrogateAction(
    const gpr::Observation& oracle_middle_point,
    const gpr::Coord& initial_orientation)
{
    DimerSurrogateActionCertificate action;
    if (gpr_model == nullptr || oracle_middle_point.R.rows() != 1 ||
        oracle_middle_point.R.cols() == 0 ||
        oracle_middle_point.G.rows() != 1 ||
        oracle_middle_point.G.cols() != oracle_middle_point.R.cols() ||
        initial_orientation.rows() != 1 ||
        initial_orientation.cols() != oracle_middle_point.R.cols() ||
        !oracle_middle_point.R.allFinite() ||
        !oracle_middle_point.G.allFinite() ||
        !initial_orientation.allFinite() ||
        !(initial_orientation.norm() > 0.0)) {
        return action;
    }

    gpr::Observation middle_point = oracle_middle_point;
    gpr::Coord orient = initial_orientation / initial_orientation.norm();
    gpr::Coord R_latest_conv;
    gpr::Coord R_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord R_new;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;
    bool require_midpoint_oracle = false;
    const double stop_dimer_gp = surrogateForceTolerance(oracle_middle_point);
    try {
        (void)performRotationAndTranslationWithGPR(
            stop_dimer_gp, middle_point, orient, R_latest_conv, R_previous,
            orient_latest_conv, orient_previous, R_new, num_esmax, num_es1,
            /*outer_iter_idx=*/0, require_midpoint_oracle, &action,
            /*stop_after_first_action=*/true, &oracle_middle_point);
    } catch (const std::runtime_error& error) {
        log_man << "GP action preview could not certify a step: "
                << error.what() << "\n";
        first_surrogate_action_ = {};
        return {};
    }
    return action;
}

#ifdef WITH_HDF5
// Dimer traces append to an existing file or create it when absent.
void AtomicDimer::writeHDF5(const gpr::Observation& middle_point,
                            const std::string& addl_group, const size_t& idx)
{
    if (!hdf5_trace_enabled_) return;
#ifdef GPR_LINALG_SCALAPACK
    // Rank-gate so concurrent ranks do not race on the shared H5 file.
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank != 0) return;
    }
#endif
    // The dimer trace is a debug artifact. An I/O failure on it -- a stale
    // truncated gpridge_out.h5 left by an earlier crashed run, a locked
    // file, a full disk -- must never abort the optimization: the burst
    // result is valid whether or not the trace was recorded. (Baker 02 at
    // np16 aborted on 'H5Dump: failed to open/create gpridge_out.h5,
    // File has been truncated'.)
    try {
        gpr::io::H5Dumper file(hdf5_trace_path_,
                               gpr::io::H5Dumper::Mode::OpenOrCreate);
        const std::string base = "/" + addl_group + "/" + std::to_string(idx);
        file.dump(base + "/positions", middle_point.R.data(),
                  middle_point.R.size());
        file.dump(base + "/gradients", middle_point.G.data(),
                  middle_point.G.size());
        file.dump(base + "/energy", middle_point.E.data(),
                  middle_point.E.size());
    } catch (const std::exception& e) {
        std::cerr << "[dimer] HDF5 trace write skipped: " << e.what() << "\n";
    }
}
#endif

#ifdef USE_READCON_DB
void AtomicDimer::setTraceCorpus(const std::string& db_path)
{
    trace_corpus_.reset();
    trace_con_path_.clear();
    // A mismatched library is an error, not a skipped corpus.
    ::gpr::readcon_db_abi::requireCompatibleLibrary();
    try {
        std::filesystem::create_directories(db_path);
        trace_corpus_ = std::make_unique<readcon_db::Corpus>(db_path.c_str());
        trace_con_path_ = db_path + "/trace.con";
    } catch (const std::exception& e) {
        std::cerr << "[dimer] trace corpus open skipped: " << e.what() << "\n";
        trace_corpus_.reset();
    }
}
#endif

void AtomicDimer::writeTraceFrame(const gpr::Observation& obs,
                                  const std::string& phase, size_t idx)
{
#ifdef USE_READCON_DB
    if (trace_corpus_) {
        try {
            const uint64_t traj = dimerTraceTrajId(phase);
            if (traj == 0 || obs.R.rows() < 1 || obs.R.cols() < 3) return;
            readcon::RKRConFrame* frame = buildDimerTraceFrame(
                obs, phase, idx, atoms_config, cell_dimensions);
            if (!frame) return;
            // Serialize the frame via libreadcon_core and ingest the UTF-8 CON
            // text directly into libreadcon_db (C ABI 1.4) so the corpus keeps
            // the logical phase label without a temporary staging file or
            // cross-cdylib frame-handle cast.
            uint32_t n_frames = 0;
            int st = RKRDB_ERR;
            const readcon::RKRConFrame* frames[] = {frame};
            char* con_text = nullptr;
            std::uintptr_t con_len = 0;
            if (readcon::rkr_write_frames_to_string(frames, 1, &con_text,
                                                    &con_len) ==
                    readcon::RKR_STATUS_SUCCESS &&
                con_text != nullptr) {
                st = rkrdb_extend_trajectory_str(trace_corpus_->id(), traj,
                                                 con_text, phase.c_str(),
                                                 &n_frames);
            }
            readcon::rkr_free_string(con_text);
            if (!trace_con_path_.empty()) {
                readcon::RKRConFrameWriter* writer =
                    readcon::create_writer_from_path_append_c(
                        trace_con_path_.c_str());
                if (writer) {
                    (void)readcon::rkr_writer_extend(writer, frames, 1);
                    readcon::free_rkr_writer(writer);
                }
            }
            readcon::free_rkr_frame(frame);
            if (st != RKRDB_OK) {
                std::cerr << "[dimer] trace corpus extend skipped\n";
            }
        } catch (const std::exception& e) {
            std::cerr << "[dimer] trace corpus write skipped: " << e.what()
                      << "\n";
        }
        return;
    }
#endif
#ifdef WITH_HDF5
    writeHDF5(obs, phase, idx);
#else
    (void)obs;
    (void)phase;
    (void)idx;
#endif
}

void AtomicDimer::writeLatticeData(gpr::Observation& middle_point)
{
    // Print the lattice (forget about the last point if they are falling
    // beyond the cell)
    gpr::Observation tmp_obs;
    gpr::io::FileManager file_man;
    std::string full_file_name_E;
    std::string full_file_name_R;
    std::string full_file_name_G;
    gpr::vector3_reg orig_coord = gpr::coord::at(middle_point.R, 0);
    gpr::vector3_reg current_coord;
    gpr::Index_t Jmax;
    gpr::Index_t Kmax;

    orig_coord = gpr::coord::at(middle_point.R, 0);
    orig_coord(1) -= debug_output_info.offset;
    orig_coord(2) -= debug_output_info.offset;
    current_coord = orig_coord;

    // NOTE: Debug output assumes a 2D grid around a single moving atom
    Jmax = debug_output_info.offset * 2. / debug_output_info.dy + 1;
    Kmax = debug_output_info.offset * 2. / debug_output_info.dz + 1;

    // Make sure the output folder exists (portable, no shell dependency)
    std::filesystem::create_directories(debug_output_info.out_dir);

    log_man << "...Writing output files: " << file_counter << "\n";

    gpr::FieldMatrixd loc_E;
    gpr::Coord loc_R, loc_G;
    gpr::Coord loc_grid;

    loc_grid.resize(Jmax, 3 * Kmax);
    loc_E.resize(Jmax, Kmax);
    loc_R.resize(Jmax * Kmax, middle_point.R.cols());
    loc_G.resize(Jmax * Kmax, middle_point.G.cols());

    // Assuming only 1 moving atom!
    gpr::Index_t counter = 0;
    for (gpr::Index_t j = 0; j < Jmax; ++j) {
        current_coord(1) = orig_coord(1) + j * debug_output_info.dy;
        current_coord(2) = orig_coord(2);
        for (gpr::Index_t k = 0; k < Kmax; ++k) {
            tmp_obs = middle_point;
            current_coord(2) = orig_coord(2) + k * debug_output_info.dz;
            gpr::coord::set(tmp_obs.R, 0, 0, current_coord);

            calculateApproximatePotential(tmp_obs);

            loc_R.row(counter) = Eigen::Map<Eigen::RowVectorXd>(
                tmp_obs.R.data(), tmp_obs.R.size());
            loc_G.row(counter) = Eigen::Map<Eigen::RowVectorXd>(
                tmp_obs.G.data(), tmp_obs.G.size());
            *(loc_E.data() + counter) = *(tmp_obs.E.data());
            gpr::coord::set(loc_grid, j, k, current_coord);
            ++counter;
        }
    }

    full_file_name_E =
        debug_output_info.out_dir + "/" + debug_output_info.file_name_E +
        std::to_string(file_counter) + "." + debug_output_info.file_extension;

    full_file_name_R =
        debug_output_info.out_dir + "/" + debug_output_info.file_name_R +
        std::to_string(file_counter) + "." + debug_output_info.file_extension;

    full_file_name_G =
        debug_output_info.out_dir + "/" + debug_output_info.file_name_G +
        std::to_string(file_counter) + "." + debug_output_info.file_extension;

    file_man.writeXYZFile(full_file_name_R, loc_grid, std::ios::app);
    //    file_man.writeXYZFile(full_file_name_R, loc_R, std::ios::app);
    file_man.writeXYZFile(full_file_name_G, loc_G, std::ios::app);
    file_man.writePlainFile(full_file_name_E, loc_E, std::ios::app);

    ++file_counter;
}

double AtomicDimer::performSurrogateRotation(gpr::Observation& middle_point,
                                             gpr::Observation& approx_obs,
                                             gpr::Coord& orient,
                                             gpr::LBFGSInfo& rot_info)
{
    double curvature = 0.;
    if (!use_hssvd_analytic_curvature_) {
        // A terminal index certificate cannot select a different translator.
        // Finite-dimer rotation supplies the configured rgmin step with its
        // mode; the complete spectrum belongs to terminal verification.
        surrogate_spectrum_.valid = false;
        index_one_clamped_modes_.clear();
    }

    bool hssvd_mode_ready = false;
    gpr::Coord hssvd_orient;
    gpr::Observation hssvd_approx_obs;
    gpr::LBFGSInfo hssvd_rot_info;
    double hssvd_ritz_curvature = std::numeric_limits<double>::quiet_NaN();

    // The requested translation model needs the complete analytic spectrum.
    // Its Hessian action supports every covariance backend and active
    // residuals.
    const bool analytic_mode_required =
        use_hssvd_analytic_curvature_ && gpr_model != nullptr;
    const bool finite_stencil_rotated =
        !analytic_mode_required && max_iter_relax_rot.inner <= 0 &&
        isApproximateRotationalConvergenceReached(
            orient, approx_obs, stop_citeria_gpr.angle_rotation);

    const gpr::Coord& hssvd_mode_reference = selectHssvdModeReference(
        orient_init, orient, hssvd_mode_selection_policy_,
        preserve_initial_alignment_reference_);

    const std::pair<gpr::Coord, double> hssvd_mode_estimate =
        finite_stencil_rotated
            ? std::make_pair(gpr::Coord{},
                             std::numeric_limits<double>::quiet_NaN())
            : estimateLowestModeAndCurvatureFromGP(
                  middle_point.R, &hssvd_mode_reference,
                  use_hssvd_analytic_curvature_
                      ? SurrogateSpectrumRequest::Spectrum
                      : SurrogateSpectrumRequest::ModeOnly);
    const gpr::Coord& hssvd_mode = hssvd_mode_estimate.first;
    if (!finite_stencil_rotated && hssvd_mode.size() == orient.size()) {
        const gpr::Coord aligned_hssvd_mode =
            (gpr::field::flatDot(orient, hssvd_mode) < 0.0) ? -hssvd_mode
                                                            : hssvd_mode;
        const double alignment_norm = orient.norm() * hssvd_mode.norm();
        const double seed_mode_overlap =
            alignment_norm > 0.0
                ? std::abs(gpr::field::flatDot(orient, hssvd_mode)) /
                      alignment_norm
                : 0.0;
        const double reference_alignment_norm =
            hssvd_mode_reference.norm() * hssvd_mode.norm();
        const double reference_mode_overlap =
            hssvd_mode_reference.size() == hssvd_mode.size() &&
                    reference_alignment_norm > 0.0
                ? std::abs(
                      gpr::field::flatDot(hssvd_mode_reference, hssvd_mode)) /
                      reference_alignment_norm
                : 0.0;
        const bool have_midpoint_prediction =
            approx_obs.R.rows() >= 1 && approx_obs.G.rows() >= 1 &&
            approx_obs.R.cols() == middle_point.R.cols() &&
            approx_obs.G.cols() == middle_point.R.cols() &&
            approx_obs.E.rows() >= 1 && approx_obs.E.cols() >= 1 &&
            approx_obs.R.row(0).isApprox(middle_point.R.row(0));
        Eigen::RowVectorXd midpoint_gradient;
        double midpoint_energy = 0.0;
        if (have_midpoint_prediction) {
            midpoint_gradient = approx_obs.G.row(0);
            midpoint_energy = approx_obs.E(0, 0);
        }

        orient = aligned_hssvd_mode;
        gpr::Coord temp;
        updateLocation(orient, middle_point.R, temp);
        const bool have_image1_prediction =
            have_midpoint_prediction && approx_obs.R.rows() >= 2 &&
            approx_obs.G.rows() >= 2 && approx_obs.E.rows() >= 1 &&
            approx_obs.E.cols() >= 2 &&
            approx_obs.R.row(1).isApprox(temp.row(0));
        Eigen::RowVectorXd image1_gradient;
        double image1_energy = 0.0;
        if (have_image1_prediction) {
            image1_gradient = approx_obs.G.row(1);
            image1_energy = approx_obs.E(0, 1);
        }
        approx_obs.R = middle_point.R;
        gpr::field::appendRows(approx_obs.R, temp);
        if (have_midpoint_prediction) {
            if (have_image1_prediction) {
                approx_obs.G.resize(2, middle_point.R.cols());
                approx_obs.G.row(0) = midpoint_gradient;
                approx_obs.G.row(1) = image1_gradient;
                approx_obs.E.resize(1, 2);
                approx_obs.E(0, 0) = midpoint_energy;
                approx_obs.E(0, 1) = image1_energy;
            } else {
                gpr::Observation image1_only;
                image1_only.R = temp;
                calculateApproximatePotential(image1_only);
                if (image1_only.G.rows() == 1 &&
                    image1_only.G.cols() == middle_point.R.cols() &&
                    image1_only.E.rows() >= 1 && image1_only.E.cols() >= 1) {
                    approx_obs.G.resize(2, middle_point.R.cols());
                    approx_obs.G.row(0) = midpoint_gradient;
                    approx_obs.G.row(1) = image1_only.G.row(0);
                    approx_obs.E.resize(1, 2);
                    approx_obs.E(0, 0) = midpoint_energy;
                    approx_obs.E(0, 1) = image1_only.E(0, 0);
                } else {
                    calculateApproximatePotential(approx_obs);
                }
            }
        } else {
            calculateApproximatePotential(approx_obs);
        }
        hssvd_mode_ready = true;
        hssvd_orient = orient;
        hssvd_ritz_curvature = hssvd_mode_estimate.second;
        hssvd_approx_obs = approx_obs;
        hssvd_rot_info = rot_info;
        if (hssvd_mode_selection_policy_ ==
            HssvdModeSelectionPolicy::ReferenceConnectedNegative) {
            if (std::isfinite(hssvd_ritz_curvature) &&
                hssvd_ritz_curvature < 0.0) {
                log_man << "Installed HS-SVD reference-connected negative mode "
                        << "for dimer rotation";
            } else {
                log_man << "Installed HS-SVD lowest-curvature fallback; no "
                           "negative reference-connected mode";
            }
            log_man << " (reference overlap=" << reference_mode_overlap
                    << ", continuation overlap=" << seed_mode_overlap
                    << ", curvature=" << hssvd_ritz_curvature << ").\n";
        } else {
            log_man << "Installed HS-SVD minimum mode for dimer rotation.\n";
        }
    }

    // Rotate the dimer and re-calculate approximated energy and gradient
    // at image 1 when the finite trial requests a stencil update.
    if (!finite_stencil_rotated && hssvd_mode_ready &&
        max_iter_relax_rot.inner > 0) {
        requireWallClock();
        log_man << "  Inner rotational iteration: 0\n";
        const gpr::Coord orient_before_finite = orient;
        bool terminate_loop =
            rotateDimer(stop_citeria_gpr.angle_rotation, orient, rot_info,
                        middle_point, approx_obs);
        const bool finite_rotation_refused = finiteDifferenceRotationWasRefused(
            stop_citeria_gpr.angle_rotation, terminate_loop, orient,
            orient_before_finite);
        if (!terminate_loop && !finite_rotation_refused) {
            orient = hssvd_orient;
            approx_obs = hssvd_approx_obs;
            rot_info = hssvd_rot_info;
        }
    } else if (!finite_stencil_rotated) {
        for (gpr::Index_t inner_iter_rot = 0;
             inner_iter_rot < max_iter_relax_rot.inner; ++inner_iter_rot) {
            requireWallClock();
            log_man << "  Inner rotational iteration: " << inner_iter_rot
                    << "\n";
            const gpr::Coord orient_before_finite = orient;
            bool terminate_loop =
                rotateDimer(stop_citeria_gpr.angle_rotation, orient, rot_info,
                            middle_point, approx_obs);

            if (terminate_loop) break;
            if (finiteDifferenceRotationWasRefused(
                    stop_citeria_gpr.angle_rotation, terminate_loop, orient,
                    orient_before_finite))
                break;
        }
    }

    // The curvature belongs to the refreshed mode at the fixed midpoint.
    double cached_hssvd_curvature = std::numeric_limits<double>::quiet_NaN();
    if (use_hssvd_analytic_curvature_ && hssvd_mode_ready &&
        std::isfinite(hssvd_ritz_curvature) && orient.size() > 0 &&
        orient.rows() == hssvd_orient.rows() &&
        orient.cols() == hssvd_orient.cols() && orient.allFinite() &&
        hssvd_orient.allFinite()) {
        const double orient_norm = orient.norm();
        const double mode_norm = hssvd_orient.norm();
        const double norm_product = orient_norm * mode_norm;
        const double alignment =
            std::abs(gpr::field::flatDot(orient, hssvd_orient));
        const double orientation_tol =
            std::sqrt(std::numeric_limits<double>::epsilon()) *
            std::max(1.0, norm_product);
        if (norm_product > 0.0 &&
            std::abs(norm_product - alignment) <= orientation_tol)
            cached_hssvd_curvature = hssvd_ritz_curvature;
    }
    curvature =
        calculateCurvature(orient, approx_obs, use_hssvd_analytic_curvature_,
                           cached_hssvd_curvature);

    return curvature;
}

double AtomicDimer::performRotationAndTranslationPure(
    gpr::Observation& middle_point, gpr::Observation& approx_obs,
    gpr::Coord& orient, gpr::Coord& R_new, gpr::LBFGSInfo& rot_info,
    gpr::LBFGSInfo& trans_info)
{
    const double curvature =
        performSurrogateRotation(middle_point, approx_obs, orient, rot_info);
    // The caller ends the relaxation phase on a non-finite curvature.
    if (std::isfinite(curvature))
        translateDimer(middle_point, orient, approx_obs, curvature, trans_info,
                       R_new);

    return curvature;
}

gpr::Coord AtomicDimer::lowestModeFromGradientJacobian(
    const gpr::FieldMatrixd& gradient_jacobian, const gpr::Coord& R) const
{
    if (gradient_jacobian.rows() != gradient_jacobian.cols() ||
        gradient_jacobian.rows() == 0)
        return {};

    const Eigen::Index dof = gradient_jacobian.cols();
    const Eigen::MatrixXd Q = projectedCartesianBasis(R, dof, atoms_config);
    if (Q.cols() == 0) return {};

    const Eigen::MatrixXd H =
        0.5 * (Eigen::MatrixXd(gradient_jacobian) +
               Eigen::MatrixXd(gradient_jacobian).transpose());
    Eigen::MatrixXd Hsub = Q.transpose() * H * Q;
    Hsub = (0.5 * (Hsub + Hsub.transpose())).eval();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Hsub);
    if (es.info() != Eigen::Success || es.eigenvectors().cols() == 0) return {};

    return rowModeFromVector(Q * es.eigenvectors().col(0));
}

std::pair<gpr::Coord, double> AtomicDimer::estimateLowestModeAndCurvatureFromGP(
    const gpr::Coord& R, const gpr::Coord* seed_orient,
    SurrogateSpectrumRequest request)
{
    gpr::ScopedPhaseTimer mode_timer(gp_mode_seconds_);
    if (profile_phase_timing_) ++gp_mode_calls_;
    const bool resolve_full_spectrum =
        request != SurrogateSpectrumRequest::ModeOnly;
    const double no_curvature = std::numeric_limits<double>::quiet_NaN();
    auto empty_mode = [&]() -> std::pair<gpr::Coord, double> {
        return {gpr::Coord{}, no_curvature};
    };
    surrogate_spectrum_.valid = false;
    index_one_clamped_modes_.clear();
    last_asserted_negative_modes_ = 0;
    if (gpr_model == nullptr || R.rows() != 1 || R.cols() == 0)
        return empty_mode();

    const Eigen::Index dof = R.cols();
    const Eigen::MatrixXd Q = projectedCartesianBasis(R, dof, atoms_config);
    if (Q.cols() == 0) return empty_mode();

    gpr::GaussianProcessRegression::PreparedHssvdHessianVector prepared_hssvd;
    bool have_prepared_hssvd =
        gpr_model->prepareMeanHessianVectorHssvd(R, prepared_hssvd);
    const auto scoped_hessian =
        have_prepared_hssvd
            ? gpr::GaussianProcessRegression::MeanHessianAction{}
            : gpr_model->prepareMeanHessian(R);
    auto apply_hssvd_hessian = [&](const Eigen::VectorXd& q_cart,
                                   Eigen::VectorXd& hv_cart) -> bool {
        if (have_prepared_hssvd)
            return gpr_model->applyMeanHessianVectorHssvd(prepared_hssvd,
                                                          q_cart, hv_cart);
        return scoped_hessian && scoped_hessian(q_cart, hv_cart);
    };

    auto projected_seed = [&](const gpr::Coord* seed) -> Eigen::VectorXd {
        if (seed == nullptr || seed->rows() != 1 || seed->cols() != dof ||
            !seed->allFinite())
            return Eigen::VectorXd{};
        Eigen::VectorXd q = Q.transpose() * seed->transpose();
        if (!q.allFinite()) return Eigen::VectorXd{};
        return q;
    };

    Eigen::VectorXd q0 = projected_seed(seed_orient);
    if (q0.size() != Q.cols() || !q0.allFinite() || q0.norm() == 0.0) {
        q0 = projected_seed(&orient_init);
        if (q0.size() != Q.cols() || !q0.allFinite() || q0.norm() == 0.0) {
            q0 = Eigen::VectorXd::Zero(Q.cols());
            q0(0) = 1.0;
        }
    }

    auto full_subspace_solve = [&]() -> std::pair<gpr::Coord, double> {
        Eigen::MatrixXd HQ;
        const bool have_hessian_block =
            have_prepared_hssvd &&
            gpr_model->applyMeanHessianBlockHssvd(prepared_hssvd, Q, HQ) &&
            HQ.rows() == dof && HQ.cols() == Q.cols() && HQ.allFinite();
        if (!have_hessian_block) {
            HQ.resize(dof, Q.cols());
            for (Eigen::Index c = 0; c < Q.cols(); ++c) {
                Eigen::VectorXd hv;
                if (!apply_hssvd_hessian(Q.col(c), hv) || hv.size() != dof ||
                    !hv.allFinite())
                    return empty_mode();
                HQ.col(c) = hv;
            }
        }

        Eigen::MatrixXd Hsub = Q.transpose() * HQ;
        Hsub = (0.5 * (Hsub + Hsub.transpose())).eval();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Hsub);
        if (es.info() != Eigen::Success || es.eigenvectors().cols() == 0)
            return empty_mode();
        // The projected Hessian is solved by whichever LAPACK the build
        // linked. Canonical pairs make the mode, and the negative count,
        // the same for OpenBLAS and the reference library.
        Eigen::VectorXd evals = es.eigenvalues();
        Eigen::MatrixXd evecs = es.eigenvectors();
        gpr::linalg::canonicalizeEigenpairs(evals, evecs);

        const Eigen::Index mode_index = selectHssvdModeIndex(
            evals, evecs, q0, hssvd_mode_selection_policy_);
        if (!resolve_full_spectrum)
            return {rowModeFromVector(Q * evecs.col(mode_index)),
                    evals(mode_index)};
        double curvature_scale = 0.0;
        for (Eigen::Index i = 0; i < evals.size(); ++i)
            if (std::isfinite(evals(i)))
                curvature_scale = std::max(curvature_scale, std::abs(evals(i)));
        Eigen::Index negative_mode_count = 0;
        for (Eigen::Index i = 0; i < evals.size(); ++i)
            if (gpr::linalg::curvatureIsNegative(evals(i), curvature_scale,
                                                 evals.size()))
                ++negative_mode_count;
        last_negative_mode_count_ = negative_mode_count;
        surrogate_spectrum_.valid = true;
        surrogate_spectrum_.R = R;
        surrogate_spectrum_.curvatures = evals;
        surrogate_spectrum_.modes = Q * evecs;
        surrogate_spectrum_.mode_index = mode_index;
        if (request == SurrogateSpectrumRequest::ContourProjection)
            prepareIndexOneProjection(R);
        additional_mode_.resize(0);
        additional_gp_curvature_ = std::numeric_limits<double>::quiet_NaN();
        if (evecs.cols() >= 2) {
            const Eigen::Index transverse_index = mode_index == 0 ? 1 : 0;
            additional_mode_ = Q * evecs.col(transverse_index);
            additional_gp_curvature_ = evals(transverse_index);
        }
        const double first_nonnegative_curvature =
            negative_mode_count < evals.size()
                ? evals(negative_mode_count)
                : std::numeric_limits<double>::quiet_NaN();
        log_man << "HS-SVD projected Hessian spectrum (dimension="
                << Hsub.rows() << ", negative_modes=" << negative_mode_count
                << ", lowest_curvature=" << evals(0)
                << ", selected_curvature=" << evals(mode_index)
                << ", first_nonnegative_curvature="
                << first_nonnegative_curvature
                << ", contour_projection_evaluated="
                << (request == SurrogateSpectrumRequest::ContourProjection)
                << ", index_one_clamped=" << index_one_clamped_modes_.size()
                << ", asserted_negative=" << last_asserted_negative_modes_
                << ").\n";
        gpr::Coord mode = rowModeFromVector(Q * evecs.col(mode_index));
        if (mode.size() != dof) return empty_mode();
        return {mode, evals(mode_index)};
    };

    const Eigen::Index sub_dim = Q.cols();
    if ((want_second_negative_mode_ || use_hssvd_analytic_curvature_) &&
        resolve_full_spectrum) {
        if (!have_prepared_hssvd) {
            have_prepared_hssvd =
                gpr_model->prepareMeanHessianVectorHssvd(R, prepared_hssvd);
        }
        return full_subspace_solve();
    }
    if (hssvd_mode_selection_policy_ ==
        HssvdModeSelectionPolicy::ReferenceConnectedNegative) {
        if (!have_prepared_hssvd) {
            have_prepared_hssvd =
                gpr_model->prepareMeanHessianVectorHssvd(R, prepared_hssvd);
        }
        return full_subspace_solve();
    }
    if (sub_dim <= 2) return full_subspace_solve();

    auto apply_projected_hessian = [&](const Eigen::VectorXd& q_sub,
                                       Eigen::VectorXd& out_sub) -> bool {
        const Eigen::VectorXd q_cart = Q * q_sub;
        Eigen::VectorXd hv_cart;
        if (!apply_hssvd_hessian(q_cart, hv_cart) || hv_cart.size() != dof ||
            !hv_cart.allFinite())
            return false;
        out_sub = Q.transpose() * hv_cart;
        return out_sub.allFinite();
    };

    const double spectral_residual_floor =
        std::sqrt(std::numeric_limits<double>::epsilon());
    double eigenvector_angle_tol = spectral_residual_floor;
    double eigenvalue_relative_residual_tol = 0.0;
    if (std::isfinite(stop_citeria_gpr.angle_rotation) &&
        stop_citeria_gpr.angle_rotation > 0.0) {
        const double right_angle = 0.5 * std::acos(-1.0);
        double mode_angle_budget = stop_citeria_gpr.angle_rotation;
        if (max_iter_relax_rot.inner > 0) {
            const double rotation_iterations =
                static_cast<double>(max_iter_relax_rot.inner);
            // The finite-dimer rotation estimator is omega = atan(ratio) / 2;
            // reserve that half-angle budget across configured rotations.
            mode_angle_budget = std::min(
                stop_citeria_gpr.angle_rotation,
                2.0 * stop_citeria_gpr.angle_rotation / rotation_iterations);
        }
        eigenvector_angle_tol =
            std::sin(std::min(mode_angle_budget, right_angle));
        // The dimer sees F_rot = 2r for Ritz residual r, so its convergence
        // estimator is omega = 0.5 * atan(||r|| / |lambda|).
        const double maximum_dimer_angle = 0.5 * right_angle;
        eigenvalue_relative_residual_tol =
            mode_angle_budget >= maximum_dimer_angle
                ? std::numeric_limits<double>::max()
                : std::tan(2.0 * mode_angle_budget);
    }

    Eigen::Index configured_subspace = 1;
    if (max_iter_new_pairs.inner > 0)
        configured_subspace +=
            static_cast<Eigen::Index>(max_iter_new_pairs.inner);
    if (max_iter_relax_rot.inner > 0)
        configured_subspace +=
            static_cast<Eigen::Index>(max_iter_relax_rot.inner);

    // A physical angle target and a budget spanning the projected space admit
    // an exact mode certificate with one batched HSSVD kernel contraction.
    const bool use_full_budget_block = resolve_full_spectrum &&
                                       eigenvalue_relative_residual_tol > 0.0 &&
                                       configured_subspace >= sub_dim;
    if (use_full_budget_block && !have_prepared_hssvd)
        have_prepared_hssvd =
            gpr_model->prepareMeanHessianVectorHssvd(R, prepared_hssvd);
    if (use_full_budget_block && have_prepared_hssvd)
        return full_subspace_solve();

    gpr::linalg::RayleighRitzOptions rr_options;
    rr_options.max_subspace = std::min(sub_dim, configured_subspace);
    rr_options.relative_residual_tolerance = spectral_residual_floor;
    rr_options.eigenvalue_relative_residual_tolerance =
        eigenvalue_relative_residual_tol;
    rr_options.eigenvector_angle_tolerance = eigenvector_angle_tol;
    rr_options.allow_full_subspace_fallback = true;

    const auto result = gpr::linalg::lowestEigenpairRayleighRitz(
        sub_dim, apply_projected_hessian, q0, rr_options);
    if (result.converged && result.eigenvector.size() == sub_dim &&
        result.eigenvector.allFinite() && std::isfinite(result.eigenvalue)) {
        gpr::Coord mode = rowModeFromVector(Q * result.eigenvector);
        if (mode.size() == dof) return {mode, result.eigenvalue};
    }

    return full_subspace_solve();
}

gpr::Coord AtomicDimer::estimateLowestModeFromGP(const gpr::Coord& R,
                                                 const gpr::Coord* seed_orient)
{
    return estimateLowestModeAndCurvatureFromGP(R, seed_orient).first;
}

void AtomicDimer::callGeneralPotentialFromEON(
    const gpr::vector3_reg (&cell_dimensions)[3], gpr::Observation& mid_point,
    pot::PotentialWrapper& potential)
{
    long N;
    const double* R;
    const int* atomicNrs;
    double* F;
    double* U;
    const double box[9] = {
        cell_dimensions[0](0), cell_dimensions[0](1), cell_dimensions[0](2),
        cell_dimensions[1](0), cell_dimensions[1](1), cell_dimensions[1](2),
        cell_dimensions[2](0), cell_dimensions[2](1), cell_dimensions[2](2)};

    // One energy per configuration, gradient same shape as coordinates
    mid_point.E.resize(mid_point.R.rows(), 1);
    mid_point.G.resize(mid_point.R.rows(), mid_point.R.cols());

    // Total number of moving atoms
    N = gpr::coord::numPoints(mid_point.R);

    // Position at middle point
    R = mid_point.R.data();

    // Force at middle point
    F = mid_point.G.data();

    // Energy at middle point
    U = mid_point.E.data();

    // eOn and rgpot pass one species per coordinate atom, the moving set.
    // A loaded configuration stores frozen atoms first, so the full
    // atomicNrs pointer would compare those species with the moving ones.
    std::vector<int> moving_species;
    const Eigen::Index species_n = atoms_config.atomicNrs.size();
    if (species_n > 0 && atoms_config.is_frozen.size() == species_n) {
        moving_species.reserve(static_cast<std::size_t>(species_n));
        for (Eigen::Index atom = 0; atom < species_n; ++atom) {
            if (atoms_config.is_frozen(0, atom) != MOVING_ATOM) continue;
            moving_species.push_back(atoms_config.atomicNrs(0, atom));
        }
        atomicNrs = moving_species.data();
    } else {
        atomicNrs = atoms_config.atomicNrs.data();
    }

    // Call for the potential calculations
    gpr::requireWallClock(wall_clock_limit_);
    {
        gpr::ScopedPhaseTimer oracle_timer(gpr::PhaseTimers::oracle_seconds);
        potential.force(N, R, atomicNrs, F, U, nullptr /*variance*/, box);
    }
}

bool AtomicDimer::certifyStoppedForce(pot::PotentialWrapper& potential,
                                      double step, int& calls)
{
    calls = 0;
    if (!(step > 0.0) || !std::isfinite(step)) return false;
    const Eigen::VectorXd origin = getFinalCoordOfMidPoint();
    const Eigen::Index dof = origin.size();
    if (dof == 0 || dof % 3 != 0 || !origin.allFinite()) return false;
    const Eigen::Index n_atoms = dof / 3;
    Eigen::VectorXd masses = Eigen::VectorXd::Ones(n_atoms);
    if (atoms_config.atomic_masses.size() == n_atoms)
        masses = atoms_config.atomic_masses;
    // Rigid motions are zero modes only of a free system. Frozen atoms, or
    // a single atom with no internal coordinate, anchor every direction.
    const bool anchored = is_subsystem(atoms_config) || n_atoms == 1;
    const auto counted = [&](const auto& evaluate) {
        const gpr::Index_t before = getNumEvaluations();
        const bool ok = evaluate();
        calls += static_cast<int>(getNumEvaluations() - before);
        return ok;
    };
    const bool periodic = gpr::geometry::cellIsMicLattice(atoms_config.cell);
    gpr::neb::VibrationalIndexMeasurement latest;
    Eigen::VectorXd certified_axis;
    double certified_curvature = std::numeric_limits<double>::quiet_NaN();
    const auto measure = [&]() {
        gpr::optim::ForceStopMeasurement measured;
        certified_axis.resize(0);
        certified_curvature = std::numeric_limits<double>::quiet_NaN();
        const Eigen::VectorXd center = getFinalCoordOfMidPoint();
        if (vibrational_stencil_ == gpr::optim::VibrationalStencil::Lanczos) {
            const bool center_held = middle_point_final.G.rows() == 1 &&
                                     middle_point_final.G.cols() == dof &&
                                     middle_point_final.G.allFinite();
            Eigen::VectorXd center_grad;
            if (center_held)
                center_grad = middle_point_final.G.row(0).transpose();
            Eigen::VectorXd mode_hint;
            const bool has_hint =
                orient_final.rows() == 1 && orient_final.cols() == dof &&
                orient_final.allFinite() && orient_final.row(0).norm() > 0.0;
            if (has_hint)
                mode_hint = orient_final.row(0).transpose().normalized();
            const gpr::Index_t before = getNumEvaluations();
            const auto force_fn = [&](const Eigen::VectorXd& point) {
                gpr::Observation probe;
                probe.R = point.transpose();
                if (!evaluateAccurateProbe(probe, potential))
                    return Eigen::VectorXd{};
                broadcastObservation(probe);
                return Eigen::VectorXd(probe.G.row(0).transpose());
            };
            const gpr::neb::detail::LanczosForceBatchFn force_batch_fn =
                [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
                if (points.cols() <= 0 || points.rows() != dof) return {};
                gpr::Observation probes;
                probes.R = points.transpose();
                std::string failure;
                if (!acquireAccurateProbe(probes, potential,
                                          oracle_batch_chunk_, failure)) {
                    log_man << "Force-stop certificate: block-Lanczos batch "
                               "failed: "
                            << failure << "\n";
                    return {};
                }
                broadcastObservation(probes);
                return probes.G;
            };
            gpr::neb::NEBHvpOracle hvp_fn;
            if (potential.hasHvp()) {
                hvp_fn = [&](const Eigen::VectorXd& point,
                             const Eigen::VectorXd& dir) {
                    Eigen::VectorXd hv;
                    if (!evaluateAccurateHvp(point, dir, potential, hv))
                        return Eigen::VectorXd{};
                    return hv;
                };
            }
            const auto lanczos = gpr::neb::detail::measureLanczosIndex(
                center, masses, step, step, force_fn,
                center_held ? &center_grad : nullptr, nullptr,
                has_hint ? &mode_hint : nullptr, nullptr, periodic, anchored,
                hvp_fn ? &hvp_fn : nullptr, &force_batch_fn);
            measured.calls = static_cast<int>(getNumEvaluations() - before);
            calls += measured.calls;
            latest = lanczos.measurement;
            if (!latest.measured) {
                log_man << "Force-stop certificate: block-Lanczos failed: "
                        << latest.reason << "\n";
                return measured;
            }
            if (latest.pass && lanczos.modes.cols() >= 1 &&
                lanczos.modes.rows() == dof && latest.curvatures.size() >= 1 &&
                std::isfinite(latest.curvatures(0)) &&
                latest.curvatures(0) < 0.0) {
                const Eigen::VectorXd mode0 = lanczos.modes.col(0);
                if (mode0.allFinite() && mode0.norm() > 0.0) {
                    certified_axis = mode0.normalized();
                    certified_curvature = latest.curvatures(0);
                }
            }
            log_man << "Force-stop certificate: " << latest.negative
                    << " negative, " << latest.unresolved << " unresolved, "
                    << latest.positive << " positive modes (resolution "
                    << latest.resolution << ")\n";
            measured.measured = latest.measured;
            measured.first_order = latest.pass;
            measured.higher_order = latest.negative > 1;
            return measured;
        }
        const Eigen::MatrixXd directions = gpr::optim::stencilDirectionsForMode(
            vibrational_stencil_, center, masses, periodic, anchored);
        const Eigen::Index count = directions.cols();
        // The removed rigid columns are rebuilt about the center gradient.
        // The midpoint already holds it unless it was never evaluated.
        const bool center_held =
            count == dof || (middle_point_final.G.rows() == 1 &&
                             middle_point_final.G.cols() == dof &&
                             middle_point_final.G.allFinite());
        gpr::Observation probes;
        probes.R.resize(2 * count + (center_held ? 0 : 1), dof);
        probes.R.topRows(2 * count) =
            gpr::optim::centralDifferencePoints(center, step, directions)
                .transpose();
        if (!center_held) probes.R.row(2 * count) = center.transpose();
        const gpr::Index_t before = getNumEvaluations();
        std::string failure;
        const bool ok = acquireAccurateProbe(probes, potential,
                                             oracle_batch_chunk_, failure);
        measured.calls = static_cast<int>(getNumEvaluations() - before);
        calls += measured.calls;
        if (!ok) {
            log_man << "Force-stop certificate: stencil failed: " << failure
                    << "\n";
            return measured;
        }
        broadcastObservation(probes);
        Eigen::MatrixXd actions(dof, count);
        for (Eigen::Index k = 0; k < count; ++k)
            actions.col(k) =
                (probes.G.row(2 * k) - probes.G.row(2 * k + 1)).transpose() /
                (2.0 * step);
        const Eigen::VectorXd center_gradient =
            center_held && count < dof
                ? Eigen::VectorXd(middle_point_final.G.row(0).transpose())
                : (center_held
                       ? Eigen::VectorXd()
                       : Eigen::VectorXd(probes.G.row(2 * count).transpose()));
        const Eigen::MatrixXd columns =
            gpr::optim::hessianColumnsFromDirections(center, center_gradient,
                                                     directions, actions);
        if (columns.rows() != dof) {
            log_man << "Force-stop certificate: Hessian columns cannot be "
                       "formed\n";
            return measured;
        }
        const auto index = gpr::optim::analyzeStencilIndex(
            columns, center, masses, &directions, anchored, periodic);
        latest = gpr::neb::detail::measurementFromIndex(index, masses, step,
                                                        nullptr);
        if (latest.pass) {
            // The gate and the reported axis must use the same measured mode.
            const Eigen::MatrixXd mode =
                gpr::optim::forceStopLowestModes(index, masses, 1);
            if (mode.cols() == 1) {
                const double curvature = mode.col(0).dot(columns * mode.col(0));
                if (std::isfinite(curvature) && curvature < 0.0) {
                    certified_axis = mode.col(0);
                    certified_curvature = curvature;
                }
            }
        }
        log_man << "Force-stop certificate: " << latest.negative
                << " negative, " << latest.unresolved << " unresolved, "
                << latest.positive << " positive modes (resolution "
                << latest.resolution << ")\n";
        measured.measured = latest.measured;
        measured.first_order = latest.pass;
        measured.higher_order = latest.negative > 1;
        return measured;
    };
    const auto move_to = [&](const Eigen::VectorXd& point) {
        gpr::Observation moved;
        moved.R = point.transpose();
        if (!counted([&]() { return evaluateAccurateProbe(moved, potential); }))
            return false;
        broadcastObservation(moved);
        middle_point_final = moved;
        middle_point_init = moved;
        return true;
    };
    const gpr::optim::ForceStopStencilPlan plan =
        gpr::optim::planForceStopStencil(gpr::optim::SaddleSearchFamily::Dimer,
                                         /*requested=*/true);
    auto outcome = gpr::optim::runForceStopCertificate(
        measure,
        [&]() {
            if (latest.step.size() != dof) return -1;
            return move_to(getFinalCoordOfMidPoint() + latest.step) ? 1 : -1;
        },
        plan);
    if (outcome.needs_min_mode_escape && latest.step.size() == dof &&
        latest.step.norm() > 0.0) {
        // Same escape the band and the gprd force stop take: leave the
        // higher-order point along the extra negative mode and certify
        // the geometry that is reached.
        double length = latest.step.norm();
        Eigen::VectorXd direction = latest.step / length;
        for (int escape = 0; outcome.needs_min_mode_escape &&
                             escape < gpr::optim::forceStopMinModeEscapes();
             ++escape) {
            length *= 2.0;
            if (!move_to(getFinalCoordOfMidPoint() + length * direction)) break;
            outcome = gpr::optim::runForceStopCertificate(
                measure, [&]() { return -1; }, plan);
            if (latest.step.size() == dof && latest.step.norm() > 0.0)
                direction = latest.step / latest.step.norm();
        }
    }
    const bool under_tolerance =
        forceNormForConvergence(middle_point_final) < stop_citeria_dimer.force;
    const bool mode_established = certified_axis.size() == dof &&
                                  std::isfinite(certified_curvature) &&
                                  certified_curvature < 0.0;
    if (!(outcome.certified && under_tolerance)) return false;
    if (!mode_established) {
        log_man << "Force-stop certificate: no negative eigenvector; not "
                   "converged.\n";
        return false;
    }
    // The stencil solver's sign is arbitrary. Keep the hemisphere of the
    // orientation stored before this certificate. The Rayleigh quotient
    // is unchanged.
    if (orient_final.rows() == 1 && orient_final.cols() == dof &&
        orient_final.allFinite() &&
        orient_final.row(0).dot(certified_axis) < 0.0)
        certified_axis = -certified_axis;
    orient_final.resize(1, dof);
    orient_final.row(0) = certified_axis.transpose();
    curvature_final = certified_curvature;
    return true;
}

bool AtomicDimer::requireOracleBudget(Eigen::Index rows)
{
    requireWallClock();
    if (max_oracle_calls_ == 0 || rows <= 0) return true;
    const gpr::Index_t used = getNumEvaluations();
    if (used < max_oracle_calls_ &&
        static_cast<gpr::Index_t>(rows) <= max_oracle_calls_ - used)
        return true;
    if (!oracle_budget_unwinds_) return false;
    throw OracleBudgetExhausted(
        "the oracle budget of " + std::to_string(max_oracle_calls_) +
        " calls does not cover " + std::to_string(rows) + " more (" +
        std::to_string(used) + " used)");
}

void AtomicDimer::certifyExecuteForceStop(pot::PotentialWrapper& potential)
{
    force_stop_certified_ = false;
    force_stop_certificate_calls_ = 0;
    // The OTGPD search stops on the force alone, without a stencil.
    if (otgpd_search_ || !final_converged_ ||
        !(force_stop_certificate_step_ > 0.0) || external_terminal_certificate_)
        return;
    const auto before = getNumEvaluations();
    int calls = 0;
    const auto stopCertificate = [&](DimerRelaxationTerminationReason reason,
                                     const char* message) {
        force_stop_certificate_calls_ =
            static_cast<int>(getNumEvaluations() - before);
        final_converged_ = false;
        relaxation_termination_reason_ = reason;
        log_man << "Force-stop certificate not completed: " << message
                << "; not converged.\n";
    };
    try {
        force_stop_certified_ =
            certifyStoppedForce(potential, force_stop_certificate_step_, calls);
    } catch (const gpr::WallClockLimitReached&) {
        stopCertificate(DimerRelaxationTerminationReason::WallClockLimit,
                        "wall-clock limit reached");
        return;
    } catch (const OracleBudgetExhausted& stop) {
        stopCertificate(DimerRelaxationTerminationReason::OracleBudget,
                        stop.what());
        return;
    }
    force_stop_certificate_calls_ =
        static_cast<int>(getNumEvaluations() - before);
    if (force_stop_certified_) {
        log_man << "Force-stop certificate: one negative mode at the "
                   "returned midpoint ("
                << calls << " oracle calls).\n";
        return;
    }
    final_converged_ = false;
    relaxation_termination_reason_ =
        DimerRelaxationTerminationReason::UncertifiedForceStop;
    log_man << "Force-stop certificate refused the midpoint: the true force "
               "is under tolerance but the stencil does not measure exactly "
               "one negative mode ("
            << calls << " oracle calls); not a saddle, not converged.\n";
}

void AtomicDimer::evaluateAccurateEnergyAndForceAtMidPoint(
    gpr::Observation& middle_point, pot::PotentialWrapper& general_potential)
{
    aux::ProblemSetUp problem_setup;

    // Helper: call potential (MPI distribution handled in
    // calculateGeneralPotential)
    auto callPotential = [&](gpr::Observation& obs) {
        problem_setup.calculateGeneralPotential(
            atoms_config, cell_dimensions, obs, general_potential,
            num_of_gen_potential_calls, oracle_batch_chunk_);
    };

    const bool supplied_measurement =
        middle_point.R.rows() == 1 && middle_point.R.cols() > 0 &&
        middle_point_init.R.rows() == 1 &&
        middle_point_init.R.cols() == middle_point.R.cols() &&
        middle_point_init.R.allFinite() &&
        (middle_point_init.R.array() == middle_point.R.array()).all() &&
        middle_point_init.E.rows() == 1 && middle_point_init.E.cols() == 1 &&
        middle_point_init.E.allFinite() && middle_point_init.G.rows() == 1 &&
        middle_point_init.G.cols() == middle_point.R.cols() &&
        middle_point_init.G.allFinite();
    if (supplied_measurement) {
        middle_point.E = middle_point_init.E;
        middle_point.G = middle_point_init.G;
    } else {
        const auto start = std::chrono::steady_clock::now();
        // The search starts from a measured point; without one there is no
        // accepted state to fall back to, so a failure here ends the run.
        if (!requireOracleBudget(middle_point.R.rows()))
            throw std::runtime_error("the oracle budget is spent");
        try {
            callPotential(middle_point);
        } catch (const std::exception& error) {
            throw std::runtime_error(
                std::string("the oracle failed at the start geometry: ") +
                error.what());
        }
        if (!middle_point.E.allFinite() || !middle_point.G.allFinite())
            throw std::runtime_error(
                "the oracle returned a non-finite energy or force at the "
                "start geometry");
        archiveObservations(middle_point);
        if (profile_phase_timing_) {
            accurate_potential_seconds_ +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start)
                    .count();
            ++accurate_potential_calls_;
        }
    }

    // Every training energy shares its model's origin. Imported kernels,
    // attached models, and physical prior means retain absolute energies.
    E_zero_level = middle_point.E;
    if (keepsAbsoluteEnergies()) E_zero_level.setZero();
    bool observations_changed = (E_zero_level.array() != 0.0).any();
    problem_setup.cutOffEnergy(E_zero_level, middle_point.E);
    problem_setup.cutOffEnergy(E_zero_level, all_obs.E);
    // A supplied midpoint was measured, and counted, by whoever supplied it.
    recordTrueForceSecant(middle_point,
                          supplied_measurement
                              ? gpr::optim::SecantAccounting::AlreadyCounted
                              : gpr::optim::SecantAccounting::Count);

    bool retained_seed = false;
    if (all_obs.R.cols() == middle_point.R.cols() &&
        all_obs.E.rows() == all_obs.R.rows() && all_obs.E.cols() == 1 &&
        all_obs.G.rows() == all_obs.R.rows() &&
        all_obs.G.cols() == middle_point.G.cols()) {
        for (Eigen::Index row = 0; row < all_obs.R.rows(); ++row) {
            if ((all_obs.R.row(row).array() == middle_point.R.row(0).array())
                    .all()) {
                observations_changed |= (all_obs.E.row(row).array() !=
                                         middle_point.E.row(0).array())
                                            .any() ||
                                        (all_obs.G.row(row).array() !=
                                         middle_point.G.row(0).array())
                                            .any();
                all_obs.E.row(row) = middle_point.E.row(0);
                all_obs.G.row(row) = middle_point.G.row(0);
                retained_seed = true;
            }
        }
    }
    if (!retained_seed) {
        all_obs.append(middle_point);
        observations_changed = true;
    }
    // An identical measurement at an owned geometry preserves its fitted
    // posterior. Changed values and changes of energy origin require a refit.
    if (observations_changed) {
        if (gpr_model->activePosteriorRefitsEnabled())
            refit_oracle_batch_.append(middle_point);
        markObservedDataChanged();
    }
}

void AtomicDimer::recordImspeQueryHistory(const gpr::Coord& R_query)
{
    if (variance_gate_.imspe_history_size <= 0 || R_query.rows() != 1) return;
    const int D = static_cast<int>(R_query.cols());
    const int K = variance_gate_.imspe_history_size;
    if (imspe_query_history_.cols() != D || imspe_query_history_.rows() != K) {
        imspe_query_history_ = Eigen::MatrixXd::Zero(K, D);
        imspe_query_history_count_ = 0;
        imspe_query_history_head_ = 0;
    }
    imspe_query_history_.row(imspe_query_history_head_) =
        R_query.row(0).template cast<double>();
    imspe_query_history_head_ = (imspe_query_history_head_ + 1) % K;
    if (imspe_query_history_count_ < K) ++imspe_query_history_count_;
}

bool AtomicDimer::computeImspeAdmissionScore(const gpr::Coord& R_query,
                                             double& score,
                                             double& relative_gain,
                                             const bool allow_hssvd_local)
{
    score = std::numeric_limits<double>::quiet_NaN();
    relative_gain = std::numeric_limits<double>::quiet_NaN();
    if (gpr_model == nullptr || variance_gate_.imspe_history_size <= 0 ||
        R_query.rows() != 1 || R_query.cols() == 0)
        return false;

    const Eigen::Index D = R_query.cols();
    std::vector<Eigen::VectorXd> rows;
    rows.reserve(static_cast<std::size_t>(imspe_query_history_count_ + 5));
    const double duplicate_tol =
        std::sqrt(std::numeric_limits<double>::epsilon()) *
        std::sqrt(static_cast<double>(std::max<Eigen::Index>(D, 1)));

    auto push_row = [&](const gpr::Coord& R) {
        if (R.rows() != 1 || R.cols() != D) return;
        Eigen::VectorXd row = R.row(0).transpose();
        if (!row.allFinite()) return;
        if ((row - R_query.row(0).transpose()).norm() <= duplicate_tol) return;
        for (const auto& existing: rows) {
            if ((row - existing).norm() <= duplicate_tol) return;
        }
        rows.push_back(std::move(row));
    };

    for (int i = 0; i < imspe_query_history_count_; ++i) {
        gpr::Coord hist(1, D);
        hist.row(0) = imspe_query_history_.row(i);
        push_row(hist);
    }
    push_row(middle_point_init.R);
    push_row(image1.R);

    const gpr::Coord mode =
        estimateLowestModeAndCurvatureFromGP(R_query, nullptr,
                                             SurrogateSpectrumRequest::Spectrum)
            .first;
    if (mode.rows() == 1 && mode.cols() == D && mode.allFinite()) {
        gpr::Coord plus = R_query + dimer_sep * mode;
        gpr::Coord minus = R_query - dimer_sep * mode;
        push_row(plus);
        push_row(minus);
    }

    if (rows.empty()) return false;

    Eigen::MatrixXd chain_pos(static_cast<Eigen::Index>(rows.size()) + 1, D);
    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(rows.size()); ++i)
        chain_pos.row(i) = rows[static_cast<std::size_t>(i)].transpose();
    chain_pos.row(static_cast<Eigen::Index>(rows.size())) =
        R_query.row(0).template cast<double>();

    const Eigen::Index query_idx = chain_pos.rows() - 1;
    const double sigma_n2 = physicalLikelihoodNoiseVariance(*gpr_model);
    std::vector<Eigen::Index> target_queries(
        static_cast<std::size_t>(query_idx));
    std::iota(target_queries.begin(), target_queries.end(), Eigen::Index{0});
    std::optional<gpr::JointObservationVarianceReduction> reduction;
    try {
        reduction = gpr_model->calculateObservationForceVarianceReduction(
            chain_pos, query_idx, target_queries, sigma_n2, allow_hssvd_local);
    } catch (...) {
        return false;
    }
    if (!reduction || !(reduction->target_variance > 0.0)) return false;
    score = reduction->variance_reduction;
    relative_gain = score / reduction->target_variance;
    return std::isfinite(relative_gain);
}

bool AtomicDimer::maybeSoftSkipViaImspe(const gpr::Coord& R_query)
{
    const bool soft_skip_enabled =
        variance_gate_.imspe_soft_threshold > 0.0 &&
        std::isfinite(variance_gate_.imspe_soft_threshold);
    if (!soft_skip_enabled) return false;

    double score = 0.0;
    double relative_gain = 0.0;
    const bool scored =
        computeImspeAdmissionScore(R_query, score, relative_gain, true);
    recordImspeQueryHistory(R_query);

    if (scored && score < variance_gate_.imspe_soft_threshold) {
        ++imspe_soft_skipped_calls_;
        return true;
    }
    return false;
}

double AtomicDimer::effectiveEmdDedupThreshold() const
{
    // Geometric floor: a midpoint inside the dimer finite-difference
    // stencil re-samples the local region rather than visiting a
    // distinct training location.
    double threshold = emd_dedup_threshold_;
    if (gpr_model == nullptr) return threshold;
    // Information floor: the resolution limit of the gradient GP, the same
    // conversion the band admission floor uses. Rows closer than that carry
    // no curvature information at the live noise level and only degrade
    // conditioning. An invalid output scale leaves this term unset. It does
    // not fall back to a unit scale, and a negative scale does not mirror
    // its absolute value. Both floors derive from the run's own state;
    // whichever binds, applies.
    const double floor_d = gpr_model->informationResolutionFloor();
    const double d_min = floor_d > 0.0 ? floor_d : -1.0;
    // The geometric stencil floor keeps a dense (Cholesky) backend out of the
    // near-duplicate-row regime that wrecks its conditioning, so non-HS-SVD
    // runs keep whichever of {stencil, information floor} binds.
    if (!gpr_model->getHssvdBackend()) {
        if (d_min > 0.0) threshold = std::max(threshold, d_min);
        return threshold;
    }
    // Under the HS-SVD stable basis conditioning is handled directly
    // (cond(Psi)=1), so the stencil controls how finely the saddle is
    // resolved. The binding scale is the saddle-localization length
    // d_loc = tolerance / |mode curvature|: the minimum-mode force changes
    // by the convergence tolerance over d_loc, so spacing coarser than d_loc
    // cannot sample the sub-tolerance force-zero crossing, while spacing
    // finer than d_loc carries no convergence information and overfits the
    // gradient rows. The stencil shrinks toward d_loc, clamped not below the
    // GP information limit. Without a finite curvature estimate, the
    // localization scale is undefined and the geometric stencil stands.
    double eff = threshold;
    const double tol = stop_citeria_dimer.force;
    const double curv = std::abs(latest_mode_curvature_);
    if (std::isfinite(tol) && tol > 0.0 && std::isfinite(curv) && curv > 0.0) {
        const double d_loc = tol / curv;
        if (std::isfinite(d_loc) && d_loc > 0.0) eff = std::min(eff, d_loc);
    }
    if (d_min > 0.0) eff = std::max(eff, d_min);
    return eff;
}

double AtomicDimer::initialRotationStopCriterion() const
{
    const double criterion = stop_citeria_dimer.angle_rotation;
    if (otgpd_search_) return std::min(0.01, criterion * 0.1);
    return (criterion > 0.0 && std::isfinite(criterion)) ? criterion : 0.0;
}

double AtomicDimer::nearestObservationDistance(const gpr::Coord& R) const
{
    if (R.rows() == 0 || all_obs.R.rows() == 0)
        return std::numeric_limits<double>::infinity();
    aux::Distance distance;
    gpr::FieldMatrixd dist;
    distance.dist_emd(R, all_obs.R, atoms_config, dist);
    return dist.size() > 0 ? dist.minCoeff()
                           : std::numeric_limits<double>::infinity();
}

bool AtomicDimer::shouldSkipOracleByImspeAdmission(const gpr::Coord& R_query)
{
    if (gpr_model == nullptr || R_query.rows() != 1) return false;

    const double min_emd = nearestObservationDistance(R_query);
    if (!std::isfinite(min_emd) || min_emd >= effectiveEmdDedupThreshold() ||
        min_emd <= exactEmdDuplicateThreshold(R_query))
        return false;

    double score = 0.0;
    double relative_gain = 0.0;
    if (!computeImspeAdmissionScore(R_query, score, relative_gain, true))
        return false;

    const double sigma_n2 = physicalLikelihoodNoiseVariance(*gpr_model);
    double exact_score = score;
    double exact_relative_gain = relative_gain;
    if (score > sigma_n2) {
        const bool needs_exact_confirmation =
            gpr_model->getHssvdLocalPosteriorActiveSetSize() > 0;
        if (!needs_exact_confirmation ||
            !computeImspeAdmissionScore(R_query, exact_score,
                                        exact_relative_gain, false) ||
            exact_score > sigma_n2)
            return false;
    }

    ++imspe_soft_skipped_calls_;
    ++dedup_rejected_observations_;
    ++consecutive_degenerate_probes_;
    recordImspeQueryHistory(R_query);
    log_man << "IMSPE admission: skipped EMD-gray oracle (min EMD " << min_emd
            << " < " << effectiveEmdDedupThreshold() << ", score "
            << exact_score << " <= noise " << sigma_n2 << ", relative gain "
            << exact_relative_gain << ").\n";
    return true;
}

bool AtomicDimer::shouldSkipMidpointOracleByEmdNear(const gpr::Observation& obs)
{
    const gpr::Coord& R_query = obs.R;
    if (R_query.rows() != 1) return false;

    const double min_emd = nearestObservationDistance(R_query);
    if (!std::isfinite(min_emd) || min_emd >= effectiveEmdDedupThreshold())
        return false;

    const double candidate_force = forceNormForConvergence(obs);
    const double best_force = bestObservedForceNorm();
    if (std::isfinite(candidate_force) && candidate_force < best_force) {
        log_man << "EMD admission: keeping midpoint oracle for new best "
                   "force candidate (force "
                << candidate_force << " < " << best_force << ", min EMD "
                << min_emd << " < " << effectiveEmdDedupThreshold() << ").\n";
        return false;
    }

    gpr::Observation mean_obs;
    mean_obs.R = R_query;
    calculateApproximatePotential(mean_obs);
    const double mean_force = forceNormForConvergence(mean_obs);
    if (std::isfinite(mean_force) && mean_force < stop_citeria_dimer.force) {
        log_man << "EMD admission: keeping midpoint oracle for GP "
                   "convergence candidate (force "
                << mean_force << " < " << stop_citeria_dimer.force
                << ", min EMD " << min_emd << " < "
                << effectiveEmdDedupThreshold() << ").\n";
        return false;
    }

    ++dedup_rejected_observations_;
    ++consecutive_degenerate_probes_;
    recordImspeQueryHistory(R_query);
    log_man << "EMD admission: skipped midpoint oracle (min EMD " << min_emd
            << " < " << effectiveEmdDedupThreshold()
            << "); consecutive degenerate probes "
            << consecutive_degenerate_probes_ << ".\n";
    return true;
}

bool AtomicDimer::maybeSkipAccurateViaVariance(gpr::Observation& obs,
                                               DimerOracleProbeRole role)
{
    // Returns true iff the GPR posterior energy variance at obs.R is
    // below the configured acceptance threshold and the predictive
    // force variance is below the dimer force convergence scale. On
    // skip, the obs is filled with the GPR mean prediction (so the
    // caller sees a valid middle_point / image1 Observation without
    // having invoked the true potential). Non-skip preserves obs
    // unchanged.
    //
    // Threshold resolution order:
    //   1. variance_gate_.accept_tau > 0          -> absolute eV^2 cap
    //   2. variance_gate_.accept_tau_relative > 0 -> tau_rel * physical signal
    //   3. neither set                            -> gate disabled
    //
    // Path 2 is system-adaptive: the SCG re-fit updates the signal each
    // outer iteration. The cap is that fraction of the physical signal
    // variance, output_scale^2 * magnSigma2. A unit output scale leaves
    // the product equal to tau_rel * magnSigma2.
    // A feasible posterior from a failed hyperparameter fit can report small
    // variance despite a large force error. It cannot certify an oracle skip.
    if (gpr_model == nullptr || gpr_model->failedOptim()) return false;
    const auto suppress_call = [&]() {
        if (training_policy_ == nullptr ||
            !policySuppressesAccurateCall(obs, role))
            return false;
        calculateApproximatePotential(obs);
        ++variance_skipped_accurate_calls_;
        return true;
    };
    const bool emd_near_midpoint_skip_enabled =
        role == DimerOracleProbeRole::Midpoint &&
        variance_gate_.pre_oracle_emd_near_skip;
    if (emd_near_midpoint_skip_enabled &&
        shouldSkipMidpointOracleByEmdNear(obs)) {
        calculateApproximatePotential(obs);
        ++variance_skipped_accurate_calls_;
        return true;
    }
    const bool allow_imspe_soft_skip =
        role == DimerOracleProbeRole::StructuralImage1;
    const bool imspe_soft_skip_enabled =
        allow_imspe_soft_skip && variance_gate_.imspe_soft_threshold > 0.0 &&
        std::isfinite(variance_gate_.imspe_soft_threshold);
    if (imspe_soft_skip_enabled && shouldSkipOracleByImspeAdmission(obs.R)) {
        calculateApproximatePotential(obs);
        return true;
    }
    double tau = variance_gate_.accept_tau;
    if (tau <= 0.0) {
        const double tau_rel = variance_gate_.accept_tau_relative;
        if (tau_rel <= 0.0) {
            if (allow_imspe_soft_skip) (void)maybeSoftSkipViaImspe(obs.R);
            if (suppress_call()) return true;
            return false;
        }
        const double signal = gpr_model->physicalSignalVariance();
        if (!(signal > 0.0)) {
            if (allow_imspe_soft_skip) (void)maybeSoftSkipViaImspe(obs.R);
            if (suppress_call()) return true;
            return false;
        }
        tau = tau_rel * signal;
    }

    // Probe variance at the query. calculateVarianceDispatched writes
    // variance (not mean) into the Observation's E / G fields -- MAP
    // writes the point-estimate variance, LAPLACE writes the mixture
    // variance (calibrated posterior including hyperparameter
    // uncertainty). The force-variance certificate uses the same norm
    // family as the final dimer force convergence test.
    //
    // Uses a reusable member scratch buffer (`variance_probe_scratch_`)
    // to avoid per-call heap allocations for .R / .E / .G on the hot
    // dimer path.
    variance_probe_scratch_.R = obs.R;
    calculateApproximateVariance(variance_probe_scratch_);
    if (variance_probe_scratch_.E.size() == 0 ||
        variance_probe_scratch_.G.size() == 0 ||
        !variance_probe_scratch_.E.allFinite()) {
        if (suppress_call()) return true;
        return false;
    }

    const double var_max = variance_probe_scratch_.E.cwiseAbs().maxCoeff();
    const double force_tau =
        stop_citeria_dimer.force * stop_citeria_dimer.force;
    if (!(force_tau > 0.0)) {
        if (suppress_call()) return true;
        return false;
    }
    const double force_var_max = maxPredictiveForceVariance(
        variance_probe_scratch_.G, convergence_force_norm);
    if (force_var_max >= force_tau) {
        if (suppress_call()) return true;
        return false;
    }

    if (var_max >= tau) {
        // Variance gate says "fire oracle". Try the IMSPE soft-skip
        // path: when the candidate is EMD-novel against the training
        // set AND its IMSPE score over the recent-query ring buffer
        // is below imspe_soft_threshold, oracling at this point
        // would not collapse summed variance over the dimer's recent
        // novel exploration neighborhood. Suppress and use the GP
        // mean. Disabled by default (imspe_soft_threshold = 0);
        // identical behaviour to the absolute / relative gate alone
        // when disabled.
        if (allow_imspe_soft_skip && maybeSoftSkipViaImspe(obs.R)) {
            calculateApproximatePotential(obs);
            return true;
        }
        if (suppress_call()) return true;
        return false;
    }

    // GP is confident; install the GPR mean prediction into obs (in
    // place of the true potential call).
    calculateApproximatePotential(obs);
    ++variance_skipped_accurate_calls_;
    return true;
}

bool AtomicDimer::appendObservationIfInformative(const gpr::Observation& obs)
{
    if (training_policy_ != nullptr && !policy_admission_passthrough_ &&
        obs.R.rows() > 0) {
        std::vector<gpr::policy::CandidatePoint> candidates;
        candidates.reserve(static_cast<std::size_t>(obs.R.rows()));
        for (Eigen::Index row = 0; row < obs.R.rows(); ++row) {
            gpr::policy::CandidatePoint point;
            point.positions = obs.R.row(row).transpose();
            if (row < obs.E.rows() && obs.E.cols() > 0)
                point.energy = obs.E(row, 0);
            if (row < obs.G.rows()) point.gradient = obs.G.row(row).transpose();
            candidates.push_back(std::move(point));
        }
        std::vector<Eigen::VectorXd> current;
        current.reserve(static_cast<std::size_t>(all_obs.R.rows()));
        for (Eigen::Index row = 0; row < all_obs.R.rows(); ++row)
            current.emplace_back(all_obs.R.row(row).transpose());
        const std::vector<int> indices =
            gpr::policy::consensusSelectTrainingPoints(*training_policy_,
                                                       candidates, current);
        if (!gpr::policy::indexListIsIdentity(
                indices, static_cast<int>(candidates.size()))) {
            if (indices.empty()) return false;
            gpr::Observation kept;
            const Eigen::Index n = static_cast<Eigen::Index>(indices.size());
            kept.R.resize(n, obs.R.cols());
            kept.E.resize(n, obs.E.cols() > 0 ? obs.E.cols() : 1);
            kept.G.resize(n, obs.G.cols() > 0 ? obs.G.cols() : obs.R.cols());
            Eigen::Index out = 0;
            for (const int index: indices) {
                if (index < 0 || index >= obs.R.rows()) continue;
                kept.R.row(out) = obs.R.row(index);
                if (index < obs.E.rows()) kept.E.row(out) = obs.E.row(index);
                if (index < obs.G.rows()) kept.G.row(out) = obs.G.row(index);
                ++out;
            }
            if (out == 0) return false;
            if (out != n) {
                kept.R.conservativeResize(out, kept.R.cols());
                kept.E.conservativeResize(out, kept.E.cols());
                kept.G.conservativeResize(out, kept.G.cols());
            }
            struct Passthrough {
                bool& flag;
                explicit Passthrough(bool& flag) : flag(flag)
                {
                    flag = true;
                }
                ~Passthrough()
                {
                    flag = false;
                }
            } passthrough(policy_admission_passthrough_);
            return appendObservationIfInformative(kept);
        }
    }
    // First row is always kept: there is nothing to dedup against, and
    // an empty all_obs would leave the GP without conditioning data.
    if (all_obs.R.rows() == 0 || obs.R.rows() == 0) {
        all_obs.append(obs);
        markObservedDataChanged();
        recordImspeQueryHistory(obs.R);
        consecutive_degenerate_probes_ = 0;
        return true;
    }

    // Minimum EMD distance from the new row to every existing
    // observation. dist_emd returns one distance per existing row
    // (1 x N_obs); the smallest is the distance to the nearest
    // neighbour. Same metric and call shape as the early-stop
    // trust-region check isInterAtomicDistanceTooBig.
    aux::Distance distance;
    gpr::FieldMatrixd dist;
    distance.dist_emd(obs.R, all_obs.R, atoms_config, dist);

    Eigen::Index min_row = 0;
    Eigen::Index min_col = 0;
    const double min_emd = (dist.size() > 0)
                               ? dist.minCoeff(&min_row, &min_col)
                               : std::numeric_limits<double>::infinity();
    if (!std::isfinite(min_emd) || min_emd >= effectiveEmdDedupThreshold()) {
        all_obs.append(obs);
        markObservedDataChanged();
        recordImspeQueryHistory(obs.R);
        consecutive_degenerate_probes_ = 0;
        return true;
    }

    double score = 0.0;
    double relative_gain = 0.0;
    const double training_noise = gpr_model
                                      ? gpr_model->getLikGaussian().getSigma2()
                                      : std::numeric_limits<double>::infinity();
    // Absolute floor in the physical units of the variance reduction.
    // training_noise is the standardized likelihood variance; dividing the
    // relative floor by the training signal coefficient keeps that ratio
    // equal to physical noise over physical signal.
    const double sigma_n2 = gpr_model
                                ? physicalLikelihoodNoiseVariance(*gpr_model)
                                : std::numeric_limits<double>::infinity();
    const bool exact_degenerate = min_emd <= exactEmdDuplicateThreshold(obs.R);
    const Eigen::Index nearest_row =
        (dist.cols() == all_obs.R.rows()) ? min_col : min_row;
    const bool have_nearest_gradient =
        nearest_row >= 0 && nearest_row < all_obs.G.rows() &&
        obs.G.rows() == 1 && obs.G.cols() == all_obs.G.cols();
    const double live_mode_curvature = std::abs(latest_mode_curvature_);
    if (gpr_model != nullptr && gpr_model->getHssvdBackend() &&
        std::isfinite(live_mode_curvature) && live_mode_curvature > 0.0 &&
        !exact_degenerate && have_nearest_gradient &&
        stop_citeria_dimer.force > 0.0) {
        const Eigen::RowVectorXd residual =
            obs.G.row(0) - all_obs.G.row(nearest_row);
        const double residual_norm = forceNormForConvergence(residual);
        if (std::isfinite(residual_norm) &&
            residual_norm > stop_citeria_dimer.force) {
            all_obs.append(obs);
            markObservedDataChanged();
            recordImspeQueryHistory(obs.R);
            consecutive_degenerate_probes_ = 0;
            log_man << "EMD admission: accepted force-residual observation "
                       "(min EMD "
                    << min_emd << " < " << effectiveEmdDedupThreshold()
                    << ", force residual " << residual_norm << " > "
                    << stop_citeria_dimer.force << ").\n";
            return true;
        }
    }
    // A dense factor keeps the force by replacing the nearest
    // representative. Appending that step would add a rank-poor column.
    // The degenerate-probe count resets only when the new force is lower
    // than the representative's.
    if (gpr_model != nullptr && !gpr_model->getHssvdBackend() &&
        std::isfinite(live_mode_curvature) && live_mode_curvature > 0.0 &&
        !exact_degenerate && have_nearest_gradient &&
        stop_citeria_dimer.force > 0.0) {
        const Eigen::RowVectorXd residual =
            obs.G.row(0) - all_obs.G.row(nearest_row);
        const double residual_norm = forceNormForConvergence(residual);
        if (std::isfinite(residual_norm) &&
            residual_norm > stop_citeria_dimer.force) {
            const double representative_force = forceNormForConvergence(
                all_obs.R.row(nearest_row), all_obs.G.row(nearest_row));
            const double candidate_force = forceNormForConvergence(obs);
            if (coalesceObservationIntoNearestEmdRepresentative(obs)) {
                if (std::isfinite(candidate_force) &&
                    std::isfinite(representative_force) &&
                    candidate_force < representative_force)
                    consecutive_degenerate_probes_ = 0;
                log_man
                    << "EMD admission: coalesced force-residual observation "
                       "into the nearest representative (min EMD "
                    << min_emd << " < " << effectiveEmdDedupThreshold()
                    << ", force residual " << residual_norm << " > "
                    << stop_citeria_dimer.force
                    << "); consecutive degenerate probes "
                    << consecutive_degenerate_probes_ << ".\n";
                return true;
            }
        }
    }
    const bool imspe_informative =
        !exact_degenerate &&
        computeImspeAdmissionScore(obs.R, score, relative_gain, true) &&
        score > sigma_n2;

    double exact_score = score;
    double exact_relative_gain = relative_gain;
    const bool needs_exact_confirmation =
        gpr_model && gpr_model->getHssvdLocalPosteriorActiveSetSize() > 0;
    // A local active-set posterior conditions on a training subset, so
    // its IMSPE score is a screening value for EMD-gray candidates. The
    // full posterior remains the admission certificate for appending a
    // near-duplicate observation.
    // Relative-gain floor: a near-duplicate (EMD-gray) row is only worth an
    // appended observation if its posterior-variance reduction beats the
    // noise-to-signal ratio in RELATIVE terms. exact_score > sigma_n2 alone is
    // too weak -- sigma_n2 is a tiny absolute floor, so a flat-variance system
    // (e.g. an over-smoothed length-scale on the simplest cases) admits a
    // stream of zero-information near-duplicates (relative_gain ~ 1e-9) and
    // never makes progress. relative_gain = score/chain_trace. The floor is
    // the training-unit noise over the training signal coefficient, equal to
    // the physical noise over the physical signal; informative rows clear it
    // by orders.
    const double magn_for_gain =
        (gpr_model != nullptr)
            ? gpr_model->getSexpAtCovarianceFunction().getMagnSigma2()
            : 0.0;
    const double rel_gain_floor =
        (magn_for_gain > 0.0 && std::isfinite(magn_for_gain) &&
         std::isfinite(training_noise) && training_noise >= 0.0)
            ? training_noise / magn_for_gain
            : 0.0;
    const bool exact_informative =
        imspe_informative &&
        (!needs_exact_confirmation ||
         computeImspeAdmissionScore(obs.R, exact_score, exact_relative_gain,
                                    false)) &&
        exact_score > sigma_n2 && std::isfinite(exact_relative_gain) &&
        exact_relative_gain > rel_gain_floor;

    if (!exact_informative) {
        // The oracle call is already paid for. A low IMSPE score says the
        // row's *location* adds no posterior-variance reduction, but its
        // observed energy/gradient can still contradict the model -- and
        // a GP that never receives the residual at the point where it is
        // wrong relaxes to the same wrong point every phase. Fold the row
        // into the nearest EMD representative (same mechanism as the
        // nonterminal convergence certificate) so the residual conditions
        // the model without adding a rank-poor row.
        if (coalesceObservationIntoNearestEmdRepresentative(obs)) {
            return true;
        }
        ++dedup_rejected_observations_;
        ++consecutive_degenerate_probes_;
        recordImspeQueryHistory(obs.R);
        log_man << "IMSPE admission: rejected EMD-near observation (min EMD "
                << min_emd << " < " << effectiveEmdDedupThreshold()
                << ", score " << exact_score << ", noise " << sigma_n2
                << ", relative gain " << exact_relative_gain
                << "); consecutive degenerate probes "
                << consecutive_degenerate_probes_ << ".\n";
        return false;
    }

    all_obs.append(obs);
    markObservedDataChanged();
    recordImspeQueryHistory(obs.R);
    ++imspe_admitted_near_duplicate_observations_;
    consecutive_degenerate_probes_ = 0;
    log_man << "IMSPE admission: accepted EMD-gray observation (min EMD "
            << min_emd << " < " << effectiveEmdDedupThreshold() << ", score "
            << exact_score << " > noise " << sigma_n2 << ", relative gain "
            << exact_relative_gain << ").\n";
    return true;
}

bool AtomicDimer::coalesceObservationIntoNearestEmdRepresentative(
    const gpr::Observation& obs)
{
    if (all_obs.R.rows() == 0 || obs.R.rows() != 1 ||
        obs.R.cols() != all_obs.R.cols() || obs.G.rows() != 1 ||
        obs.G.cols() != all_obs.G.cols() || obs.E.rows() != 1 ||
        obs.E.cols() != all_obs.E.cols())
        return false;

    aux::Distance distance;
    gpr::FieldMatrixd dist;
    distance.dist_emd(obs.R, all_obs.R, atoms_config, dist);
    if (dist.size() == 0) return false;

    Eigen::Index min_row = 0;
    Eigen::Index min_col = 0;
    const double min_emd = dist.minCoeff(&min_row, &min_col);
    if (!std::isfinite(min_emd) || min_emd >= effectiveEmdDedupThreshold() ||
        min_emd <= exactEmdDuplicateThreshold(obs.R))
        return false;

    const Eigen::Index nearest_row =
        (dist.cols() == all_obs.R.rows()) ? min_col : min_row;
    if (nearest_row < 0 || nearest_row >= all_obs.R.rows()) return false;

    all_obs.R.row(nearest_row) = obs.R.row(0);
    all_obs.E.row(nearest_row) = obs.E.row(0);
    all_obs.G.row(nearest_row) = obs.G.row(0);
    markObservedDataChanged();
    recordImspeQueryHistory(obs.R);
    // The residual conditions the model, but the probe was still a
    // re-visit of a region the data already resolves: it counts toward the
    // degenerate-probe handback like a skipped or rejected near-duplicate.
    // Resetting the counter here let a dimer bounce on one representative
    // for 200 outer iterations (16_h2po4_anion, 148 coalesced rows at a
    // force of 0.06-0.12 eV/A) with the handback never armed.
    ++consecutive_degenerate_probes_;
    log_man << "EMD admission: coalesced near-duplicate observation into "
               "nearest representative (min EMD "
            << min_emd << " < " << effectiveEmdDedupThreshold()
            << "); consecutive degenerate probes "
            << consecutive_degenerate_probes_ << ".\n";
    return true;
}

void AtomicDimer::appendConvergenceCertificateObservation(
    const gpr::Observation& obs)
{
    if (obs.R.rows() == 0) return;
    const double certificate_force = forceNormForConvergence(obs);
    if (!(std::isfinite(certificate_force) &&
          certificate_force < stop_citeria_dimer.force)) {
        const Eigen::VectorXd r_now = obs.R.row(0).transpose();
        if (last_nonterminal_certificate_r_.size() == r_now.size() &&
            (last_nonterminal_certificate_r_ - r_now).norm() == 0.0) {
            certificate_fixed_point_ = true;
            log_man << "Final convergence certificate: identical nonterminal "
                       "witness twice (|F| = "
                    << certificate_force
                    << "); the surrogate is at a fixed point below its noise "
                       "resolution and cannot move the dimer. Stopping.\n";
            return;
        }
        last_nonterminal_certificate_r_ = r_now;
        if (coalesceObservationIntoNearestEmdRepresentative(obs)) return;
        log_man << "Final convergence certificate: true midpoint witness is "
                   "nonterminal; preserving EMD/IMSPE admission state.\n";
        return;
    }
    last_nonterminal_certificate_r_.resize(0);

    const double min_emd = nearestObservationDistance(obs.R);
    if (std::isfinite(min_emd) &&
        min_emd <= exactEmdDuplicateThreshold(obs.R)) {
        log_man << "Final convergence certificate: true midpoint witness "
                   "already present in training set.\n";
        return;
    }

    all_obs.append(obs);
    markObservedDataChanged();
    recordImspeQueryHistory(obs.R);
    consecutive_degenerate_probes_ = 0;
    log_man << "Final convergence certificate: appended true midpoint "
               "witness.\n";
}

bool AtomicDimer::evaluateAccurateEnergyAndForce(
    gpr::Observation& obs, pot::PotentialWrapper& general_potential,
    bool apply_emd_dedup)
{
    return evaluateAccurateObservation(obs, general_potential, apply_emd_dedup)
        .appended;
}

bool AtomicDimer::measureCurvatureProbes(const gpr::Coord& positions,
                                         pot::PotentialWrapper& potential,
                                         gpr::Observation& raw)
{
    gpr::Observation measured;
    measured.R = positions;
    raw = gpr::Observation();
    broadcastDenseMatrix(measured.R);
    const Eigen::Index atoms = atoms_config.is_frozen.size();
    bool valid = measured.R.rows() > 0 && atoms > 0 &&
                 atoms_config.atomicNrs.size() == atoms &&
                 (atoms_config.is_frozen.array() == MOVING_ATOM).all() &&
                 measured.R.cols() == 3 * atoms && measured.R.allFinite();
    if (max_oracle_calls_ > 0) {
        const auto used = getNumEvaluations();
        valid = valid && used < max_oracle_calls_ &&
                measured.R.rows() <=
                    static_cast<Eigen::Index>(max_oracle_calls_ - used);
    }
    const auto status = pot::agreeOracleBatchStatus(
        valid ? pot::OracleBatchStatus::Ok : pot::OracleBatchStatus::Failed,
        valid ? std::string{}
              : "curvature probe batch has invalid coordinates or exceeds "
                "the remaining oracle budget",
        pot::OracleBatchLayout::world(1));
    if (status.status != pot::OracleBatchStatus::Ok) return false;
    std::string failure;
    if (!acquireAccurateProbe(measured, potential, 1, failure)) {
        log_man << "Curvature probe batch failed: " << failure << "\n";
        return false;
    }
    raw = std::move(measured);
    broadcastObservation(raw);
    return true;
}

bool AtomicDimer::evaluateAccurateProbe(
    gpr::Observation& obs, pot::PotentialWrapper& general_potential)
{
    return evaluateAccurateProbe(obs, general_potential, nullptr);
}

bool AtomicDimer::evaluateAccurateProbe(
    gpr::Observation& obs, pot::PotentialWrapper& general_potential,
    gpr::Observation* raw_observation)
{
    if (raw_observation != nullptr) *raw_observation = gpr::Observation();
    std::string failure;
    if (!acquireAccurateProbe(obs, general_potential, oracle_batch_chunk_,
                              failure)) {
        recordOracleTrialFailure("probe: " + failure);
        return false;
    }
    consecutive_oracle_failures_ = 0;
    if (raw_observation != nullptr) *raw_observation = obs;
    aux::ProblemSetUp problem_setup;
    problem_setup.cutOffEnergy(E_zero_level, obs.E);
    recordTrueForceSecant(obs);
    return obs.E.allFinite() && obs.G.allFinite();
}

bool AtomicDimer::acquireAccurateProbe(gpr::Observation& obs,
                                       pot::PotentialWrapper& general_potential,
                                       Eigen::Index batch_chunk,
                                       std::string& failure)
{
    failure.clear();
    if (!requireOracleBudget(obs.R.rows())) {
        obs.E.setConstant(std::numeric_limits<double>::quiet_NaN());
        obs.G.setConstant(std::numeric_limits<double>::quiet_NaN());
        failure = "the oracle budget is spent";
        return false;
    }
    aux::ProblemSetUp problem_setup;
    const auto start = std::chrono::steady_clock::now();
    const auto calls_before = num_of_gen_potential_calls;
    try {
        gpr::ScopedPhaseTimer oracle_timer(gpr::PhaseTimers::oracle_seconds);
        problem_setup.calculateGeneralPotential(
            atoms_config, cell_dimensions, obs, general_potential,
            num_of_gen_potential_calls, batch_chunk);
    } catch (const std::exception& error) {
        obs.E.setConstant(std::numeric_limits<double>::quiet_NaN());
        obs.G.setConstant(std::numeric_limits<double>::quiet_NaN());
        failure = error.what();
        return false;
    }
    if (!obs.E.allFinite() || !obs.G.allFinite()) {
        failure = "non-finite energy or force";
        return false;
    }
    archiveObservations(obs);
    if (profile_phase_timing_) {
        accurate_potential_seconds_ +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          start)
                .count();
        accurate_potential_calls_ += num_of_gen_potential_calls - calls_before;
    }
    return true;
}

bool AtomicDimer::evaluateAccurateHvp(const Eigen::VectorXd& moving_pos,
                                      const Eigen::VectorXd& moving_dir,
                                      pot::PotentialWrapper& potential,
                                      Eigen::VectorXd& hv_out)
{
    hv_out.resize(0);
    if (!potential.hasHvp()) return false;
    const Eigen::Index dim = moving_pos.size();
    if (dim <= 0 || dim % 3 != 0 || moving_dir.size() != dim ||
        !moving_pos.allFinite() || !moving_dir.allFinite())
        return false;
    if (!requireOracleBudget(1)) {
        recordOracleTrialFailure("hvp: the oracle budget is spent");
        return false;
    }
    requireWallClock();
    const auto start = std::chrono::steady_clock::now();
    const Eigen::Index num_atoms = atoms_config.is_frozen.size();
    if (num_atoms <= 0 || atoms_config.atomicNrs.size() != num_atoms)
        return false;

    double box[9] = {
        cell_dimensions[0](0), cell_dimensions[0](1), cell_dimensions[0](2),
        cell_dimensions[1](0), cell_dimensions[1](1), cell_dimensions[1](2),
        cell_dimensions[2](0), cell_dimensions[2](1), cell_dimensions[2](2)};
    aux::ProblemSetUp problem_setup;
    gpr::Coord full_pos;
    problem_setup.updateConf(moving_pos.transpose(), atoms_config, full_pos);
    const Eigen::Index full_dim = full_pos.cols();
    Eigen::VectorXd full_dir = Eigen::VectorXd::Zero(full_dim);
    {
        Eigen::Index counter = 0;
        for (Eigen::Index a = 0; a < num_atoms; ++a) {
            if (*(atoms_config.is_frozen.data() + a) == MOVING_ATOM) {
                full_dir.segment<3>(3 * a) = moving_dir.segment<3>(3 * counter);
                ++counter;
            }
        }
    }

    int rank = 0;
    int nprocs = 1;
    mpiWorld(rank, nprocs);
    bool ok = false;
    std::string failure;
    Eigen::MatrixXd hv_mat(1, dim);
    hv_mat.setZero();
    if (rank == 0) {
        Eigen::VectorXd full_hv = Eigen::VectorXd::Constant(
            full_dim, std::numeric_limits<double>::quiet_NaN());
        try {
            gpr::ScopedPhaseTimer oracle_timer(
                gpr::PhaseTimers::oracle_seconds);
            potential.hvp(static_cast<long>(num_atoms), full_pos.data(),
                          atoms_config.atomicNrs.data(), full_dir.data(),
                          full_hv.data(), box);
            if (full_hv.allFinite()) {
                Eigen::Index counter = 0;
                for (Eigen::Index a = 0; a < num_atoms; ++a) {
                    if (*(atoms_config.is_frozen.data() + a) == MOVING_ATOM) {
                        hv_mat.row(0).segment<3>(3 * counter) =
                            full_hv.segment<3>(3 * a).transpose();
                        ++counter;
                    }
                }
                ok = hv_mat.allFinite();
            } else {
                failure = "non-finite analytic HVP";
            }
        } catch (const std::exception& error) {
            failure = error.what();
        } catch (...) {
            failure = "analytic HVP raised a non-standard exception";
        }
    }
    num_of_gen_potential_calls += 1;
    ok = broadcastBool(ok, 0);
    if (ok) {
        broadcastDenseMatrix(hv_mat, 0);
        hv_out = hv_mat.row(0).transpose();
        consecutive_oracle_failures_ = 0;
    } else {
        recordOracleTrialFailure("hvp: " +
                                 (failure.empty() ? "failed" : failure));
    }
    if (profile_phase_timing_) {
        accurate_potential_seconds_ +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          start)
                .count();
        accurate_potential_calls_ += 1;
    }
    return ok;
}

void AtomicDimer::retainStructuralObservation(const gpr::Observation& obs)
{
    if (gpr_model->activePosteriorRefitsEnabled())
        refit_oracle_batch_.append(obs);
    all_obs.append(obs);
    markObservedDataChanged();
    recordImspeQueryHistory(obs.R);
    consecutive_degenerate_probes_ = 0;
}

AtomicDimer::AccurateObservationResult AtomicDimer::evaluateAccurateObservation(
    gpr::Observation& obs, pot::PotentialWrapper& general_potential,
    bool apply_emd_dedup)
{
    aux::ProblemSetUp problem_setup;

    // Force eval: MPI image-wise distribution lives inside
    // calculateGeneralPotential. All ranks must enter the call so the
    // collective Allreduce there sees every rank.
    auto callPotential = [&](gpr::Observation& o) {
        problem_setup.calculateGeneralPotential(
            atoms_config, cell_dimensions, o, general_potential,
            num_of_gen_potential_calls, oracle_batch_chunk_);
    };

    const auto start = std::chrono::steady_clock::now();
    // A raised oracle error and a non-finite energy or force are the same
    // failed measurement: the values are marked non-finite for callers that
    // read them, no row is kept, and the failure counts toward the bound.
    const auto rejectTrial = [&](const std::string& what) {
        obs.E.setConstant(std::numeric_limits<double>::quiet_NaN());
        obs.G.setConstant(std::numeric_limits<double>::quiet_NaN());
        recordOracleTrialFailure(what);
        return AccurateObservationResult{false, false};
    };
    if (!requireOracleBudget(obs.R.rows())) {
        obs.E.setConstant(std::numeric_limits<double>::quiet_NaN());
        obs.G.setConstant(std::numeric_limits<double>::quiet_NaN());
        return AccurateObservationResult{false, false};
    }
    try {
        gpr::ScopedPhaseTimer oracle_timer(gpr::PhaseTimers::oracle_seconds);
        callPotential(obs);
    } catch (const std::exception& error) {
        return rejectTrial(error.what());
    }
    if (!obs.E.allFinite() || !obs.G.allFinite())
        return rejectTrial("non-finite energy or force");
    consecutive_oracle_failures_ = 0;
    archiveObservations(obs);
    if (profile_phase_timing_) {
        accurate_potential_seconds_ +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          start)
                .count();
        ++accurate_potential_calls_;
    }
    problem_setup.cutOffEnergy(E_zero_level, obs.E);
    recordTrueForceSecant(obs);
    if (!apply_emd_dedup) {
        // Structural companion probe (image 1): always appended.
        retainStructuralObservation(obs);
        return {true, true};
    }
    if (gpr_model->activePosteriorRefitsEnabled())
        refit_oracle_batch_.append(obs);
    // EMD dedup at the all_obs entry point: a near-duplicate row makes
    // the GP covariance singular and per-burst SCG diverge. Reject it
    // here so the dimer's own hyperparameter optimisation always runs
    // on an EMD-distinct training set.
    return {true, appendObservationIfInformative(obs)};
}

bool AtomicDimer::image1CarriesOracleGradient() const
{
    if (image1.R.rows() != 1 || image1.G.rows() != 1 || image1.R.cols() == 0 ||
        image1.G.cols() != image1.R.cols() || !image1.R.allFinite() ||
        !image1.G.allFinite())
        return false;
    const Eigen::Index cols = image1.R.cols();
    for (Eigen::Index row = 0; row < all_obs.R.rows(); ++row) {
        if (row >= all_obs.G.rows() || all_obs.R.cols() != cols ||
            all_obs.G.cols() != cols)
            continue;
        if (!gpr::optim::coordinatesCoincideAtRoundoff(all_obs.R.row(row),
                                                       image1.R.row(0)))
            continue;
        if ((all_obs.G.row(row) - image1.G.row(0)).squaredNorm() == 0.0)
            return true;
    }
    return false;
}

void AtomicDimer::performInitialRotations(gpr::Observation& middle_point,
                                          gpr::Coord& orient,
                                          pot::PotentialWrapper& potential)
{
    gpr::Coord temp;
    gpr::Index_t outer_iter;
    gpr::Coord orient_old;
    gpr::LBFGSInfo rot_info;  // Information on rotation
    gpr::Observation approx_obs;
    const double stop_citeria_gpr_init = initialRotationStopCriterion();

    for (outer_iter = 0; outer_iter < max_iter_init_rot.outer; ++outer_iter) {
        requireWallClock();
        log_man << "Outer rotational iteration: " << outer_iter << "\n";

        // A variance or IMSPE skip stores a surrogate mean in image 1 and
        // does not append it. True-PES rotation needs the oracle gradient.
        if (image1CarriesOracleGradient() &&
            isRotationalConvergenceReached(orient, middle_point)) {
            log_man << "Rotated the initial dimer in " << outer_iter + 1
                    << " outer"
                       " iterations (total number of image evaluations: "
                    << getNumEvaluations() << ").\n";
            break;
        }

        if (!use_gpr_initial_rotations_) {
            dimer::Dimer rotation(dimer_sep, is_subsystem(atoms_config));
            gpr::Coord gradients = middle_point.G;
            gpr::field::appendRows(gradients, image1.G);
            gpr::Coord proposed_orientation;
            gpr::Observation proposed_image;
            double proposed_curvature = 0.0;
            const auto evaluate_image = [&](gpr::Observation& candidate) {
                evaluateAccurateEnergyAndForce(candidate, potential,
                                               /*apply_emd_dedup=*/false);
                return candidate.G.allFinite() && candidate.E.allFinite();
            };
            const auto step = rotation.rotateWithImage1Evaluator(
                middle_point.R, orient, gradients,
                stop_citeria_dimer.angle_rotation, true, evaluate_image,
                rot_info, proposed_orientation, proposed_curvature,
                proposed_image);
            if (step == dimer::Dimer::RotationStepResult::EvaluationFailed) {
                throw std::runtime_error(
                    "accurate initial dimer rotation failed");
            }
            orient = proposed_orientation;
            updateLocation(orient, middle_point.R, image1.R);
            // The accepted stencil carries measured forces; an in-plane
            // Hessian interpolation only supplies the rotation proposal.
            evaluateAccurateEnergyAndForce(image1, potential,
                                           /*apply_emd_dedup=*/false);
            gradients = middle_point.G;
            gpr::field::appendRows(gradients, image1.G);
            latest_mode_curvature_ =
                rotation.calculateCurvature(gradients, orient);
            gpr::Observation measured_pair = middle_point;
            measured_pair.append(image1);
            writeTraceFrame(measured_pair, "initial_rotations",
                            static_cast<size_t>(outer_iter));
            continue;
        }

        if (otgpd_search_) {
            fitOtgpdModel(true);
        } else if (curvature_requires_full_refit_ ||
                   !hasOptimizedCurrentObservedData()) {
            // A fitted model retains its parameter origin and posterior;
            // acquired forces choose the active, expanded, or full refit.
            const bool reseed =
                (!uses_external_gp_ && !preserve_seed_kernel_ &&
                 !gpr_model->hasBeenOptimized()) ||
                atoms_config.n_pt != gpr_model->getSexpAtCovarianceFunction()
                                         .getLengthScaleRef()
                                         .size();
            refitGPRModel(reseed, middle_point, orient);
        } else if (profile_phase_timing_) {
            log_man << "GP optimize skipped: observation data unchanged.\n";
        }

        orient_old = orient;
        orient = orient_init;

        approx_obs.R = middle_point.R;
        updateLocation(orient, middle_point.R, temp);
        gpr::field::appendRows(approx_obs.R, temp);
        calculateApproximatePotential(approx_obs);
        writeTraceFrame(approx_obs, "initial_rotations",
                        static_cast<size_t>(outer_iter));

        rot_info.clear();
        rot_info.num_cg_iter = middle_point.R.cols();
        rot_info.num_lbfgs_iter = middle_point.R.cols();

        gpr::Index_t inner_iter;
        bool rotation_refused = false;
        for (inner_iter = 0; inner_iter < max_iter_init_rot.inner;
             ++inner_iter) {
            requireWallClock();
            log_man << " Inner rotational iteration: " << inner_iter << "\n";
            const gpr::Coord orient_before_finite = orient;
            bool terminate_loop =
                otgpd_search_
                    ? rotateOtgpdDimer(stop_citeria_gpr_init, orient, rot_info,
                                       middle_point, approx_obs)
                    : rotateDimer(stop_citeria_gpr_init, orient, rot_info,
                                  middle_point, approx_obs);
            if (terminate_loop) break;
            if (finiteDifferenceRotationWasRefused(stop_citeria_gpr_init,
                                                   terminate_loop, orient,
                                                   orient_before_finite)) {
                rotation_refused = true;
                break;
            }
        }
        checkIfMaxIterReachedAndPrintWarning(
            inner_iter, max_iter_init_rot.inner, "dimer rotation");

        if (rotation_refused) {
            log_man << "GP dimer rotation was refused; orientation left "
                       "unchanged.\n";
            break;
        }

        if (inner_iter == 0) {
            log_man << "Rotated the initial dimer in " << outer_iter + 1
                    << " outer iterations (total number of image evaluations: "
                    << getNumEvaluations() << ").\n";
            log_man << "WARNING: Dimer orientation converged on the GP surface "
                       "(stop criteria = "
                    << stop_citeria_gpr_init
                    << "), but not on the true PES (stop criteria = "
                    << stop_citeria_dimer.angle_rotation << ").\n";
            break;
        } else {
            if (outer_iter > 0) {
                if (checkRotationalConvergence(
                        orient, orient_old,
                        stop_citeria_dimer.angle_rotation)) {
                    log_man << "Rotated the initial dimer in " << outer_iter + 1
                            << " outer iterations (total number of image "
                               "evaluations: "
                            << getNumEvaluations() << ".\n";
                    break;
                }
            }
            updateLocation(orient, middle_point.R, image1.R);
            if (otgpd_search_ ||
                !maybeSkipAccurateViaVariance(
                    image1, DimerOracleProbeRole::StructuralImage1)) {
                // Structural image-1 companion: never EMD-deduped.
                evaluateAccurateEnergyAndForce(image1, potential,
                                               /*apply_emd_dedup=*/false);
            }
        }
    }
    checkIfMaxIterReachedAndPrintWarning(outer_iter, max_iter_init_rot.outer,
                                         "initial rotations");
}

void AtomicDimer::recordContactReferences(const gpr::Observation& middle_point)
{
    seed_min_interatomic_ = std::numeric_limits<double>::quiet_NaN();
    if (middle_point.R.cols() > 0) {
        aux::Distance distance;
        gpr::FieldMatrixd dist;
        distance.mindist_interatomic(middle_point.R, atoms_config, dist);
        if (dist.size() > 0) seed_min_interatomic_ = dist.minCoeff();
    }
    // Only the starting midpoint calibrates the contact floor. Seed
    // observations can hold collapsed geometries an earlier search
    // measured, the very contacts the floor exists to block.
    if (middle_point.R.rows() > 0)
        contact_reference_geometries_ = middle_point.R.topRows(1);
    else
        contact_reference_geometries_.resize(0, 0);
}

std::pair<double, gpr::Coord> AtomicDimer::performGPRIterations(
    gpr::Observation& middle_point, gpr::Coord& orient,
    pot::PotentialWrapper& potential)
{
    if (otgpd_search_)
        return performOtgpdIterations(middle_point, orient, potential);
    gpr::Coord orient_init_gpr;
    gpr::Coord R_previous;
    gpr::Coord R_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord R_new;
    gpr::Observation approx_obs;
    double stop_dimer_gp = 0.;
    gpr::Index_t outer_iter;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;
    double curvature = 0.;

    if (secant_config_.consistency_check) purchaseSecantConsistency(potential);
    if (secant_config_.seed_curvature) seedOrientationFromSecant(orient);
    orient_init_gpr = orient;
    gpr::Coord alignment_reference = orient_init_gpr;
    converged_above_energy_ceiling_ = false;
    recordContactReferences(middle_point);
    const bool path_leashed_recovery =
        hssvd_mode_selection_policy_ ==
            HssvdModeSelectionPolicy::ReferenceConnectedNegative &&
        preserve_initial_alignment_reference_;
    double best_oracle_force = forceNormForConvergence(middle_point);
    // The progress reference belongs to the seed or an explicitly measured
    // index escape. Leaving a higher-index stationary point increases force
    // from zero, so the refused point cannot constrain that recovery phase.
    double progress_reference_force = best_oracle_force;
    // Members, so a budget stop raised inside a phase still reports them.
    gpr::Observation& best_oracle_midpoint = budget_stop_midpoint_;
    best_oracle_midpoint = middle_point;
    gpr::Observation accepted_oracle_midpoint = middle_point;
    measured_trial_trust_.reset();
    measured_trial_anchor_.resize(0, 0);
    gpr::Observation refit_oracle_midpoint = middle_point;
    gpr::Coord& best_oracle_orientation = budget_stop_orientation_;
    best_oracle_orientation = orient;
    bool use_first_hssvd_mode_as_alignment_reference =
        use_hssvd_analytic_curvature_ && !preserve_initial_alignment_reference_;
    relaxation_termination_reason_ =
        DimerRelaxationTerminationReason::Unspecified;
    first_surrogate_action_ = {};
    bool measured_rotation_pending = false;
    bool measured_recovery_pending = false;
    bool measured_trial_refit_pending = false;
    gpr::Observation certified_index_midpoint;
    bool certified_index_complete = false;
    const auto resolve_terminal_index =
        [&](gpr::Observation& recovery, bool complete_stencil_follows = true) {
            if (external_terminal_certificate_ && !higher_order_restart_ &&
                complete_stencil_follows)
                return true;
            const bool preliminary =
                external_terminal_certificate_ && complete_stencil_follows;
            const auto identical = [](const auto& first, const auto& second) {
                return first.rows() == second.rows() &&
                       first.cols() == second.cols() &&
                       (first.array() == second.array()).all();
            };
            // An index certificate belongs to this measured midpoint. Rotation
            // changes its mode proposal without changing the Hessian's inertia.
            // The cache is local to one search with one oracle and
            // configuration.
            if ((preliminary || certified_index_complete) &&
                identical(certified_index_midpoint.R, middle_point.R) &&
                identical(certified_index_midpoint.G, middle_point.G))
                return true;
            gpr::Coord measured_mode;
            if (!resolveAdditionalNegativeMode(middle_point, orient, potential,
                                               recovery, &measured_mode,
                                               preliminary))
                return false;
            certified_index_midpoint = middle_point;
            certified_index_complete = !preliminary;
            // A resolved negative direction suffices when the external
            // stencil determines the index, even with incomplete rotation.
            const bool mode_ready =
                preliminary ? terminalModeIsReady() : measuredModeIsCertified();
            if (!mode_ready && measured_mode.size() == orient.size() &&
                measured_mode.allFinite()) {
                // The index stencil uses a mass-weighted rigid constraint;
                // Cartesian dimer rotation uses its own physical subspace.
                if (std::isfinite(transition_param.rotrem_thresh)) {
                    const Eigen::MatrixXd physical =
                        gpr::optim::physicalCurvatureBasis(
                            middle_point.R, atoms_config,
                            project_measured_rotations_,
                            gpr::optim::RigidMotionMetric::Cartesian);
                    const Eigen::MatrixXd projected =
                        gpr::optim::transportPhysicalDirections(
                            measured_mode.transpose(), physical);
                    if (projected.cols() != 1) return true;
                    measured_mode = projected.col(0).transpose();
                    if (measured_mode.row(0).dot(orient.row(0)) < 0.0)
                        measured_mode *= -1.0;
                }
                orient = measured_mode;
                updateLocation(orient, middle_point.R, image1.R);
                evaluateAccurateEnergyAndForce(image1, potential,
                                               /*apply_emd_dedup=*/false);
                broadcastObservation(image1);
                synchronizeObservedData();
                recordMeasuredModeCertificate(middle_point, orient, image1);
            }
            return true;
        };
    const auto retain_measured_recovery =
        [&](const gpr::Observation& recovery) {
            refit_oracle_midpoint = recovery;
            accepted_oracle_midpoint = recovery;
            // A measured escape leaves the midpoint whose index-zero
            // expansion was recorded.
            measured_index_zero_hessian_.resize(0, 0);
            measured_index_zero_midpoint_.resize(0, 0);
            if (!dimerGeometriesCoincide(recovery.R, middle_point.R)) {
                best_oracle_force = forceNormForConvergence(recovery);
                progress_reference_force = best_oracle_force;
                best_oracle_midpoint = recovery;
                best_oracle_orientation = orient;
            }
            R_previous = recovery.R;
            orient_previous = orient;
            measured_recovery_pending = true;
            measured_rotation_pending = false;
            consecutive_degenerate_probes_ = 0;
            certificate_fixed_point_ = false;
            last_nonterminal_certificate_r_.resize(0);
        };
    measured_rotation_basis_.resize(0, 0);
    totalIterations = 0;

    for (outer_iter = 0;
         dimerPhaseBudgetAllows(outer_iter, max_iter_new_pairs.outer);
         ++outer_iter) {
        requireWallClock();
        if (oracleBudgetSpent()) {
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::OracleBudget;
            log_man << "Stopped the search: the oracle budget of "
                    << max_oracle_calls_ << " calls is spent ("
                    << getNumEvaluations() << " used) after " << outer_iter
                    << " relaxation phases; not converged.\n";
            middle_point = best_oracle_midpoint;
            orient = best_oracle_orientation;
            break;
        }
        totalIterations = outer_iter + 1;
        log_man
            << "Outer relaxation iteration: " << outer_iter
            << " (oracle_calls=" << getNumEvaluations() << ")"
            << " pt_obj=" << gpr::PhaseTimers::objective_seconds
            << " nobj=" << gpr::PhaseTimers::objective_count
            << " pt_grad=" << gpr::PhaseTimers::gradient_seconds
            << " pt_corr=" << gpr::PhaseTimers::correction_seconds
            << " pt_resid=" << gpr::PhaseTimers::residual_seconds
            << " pt_subset=" << gpr::PhaseTimers::subset_seconds
            << " pt_cond=" << gpr::PhaseTimers::condition_seconds
            << " pt_chol=" << gpr::PhaseTimers::cholesky_seconds
            << " pt_asm=" << gpr::PhaseTimers::assembly_seconds
            << " pt_pair=" << gpr::PhaseTimers::pair_objective_seconds
            << " npair=" << gpr::PhaseTimers::pair_objective_count
            << " pair_rows=" << gpr::PhaseTimers::pair_max_joint_rows
            << " pt_pair_cov=" << gpr::PhaseTimers::pair_covariance_seconds
            << " pt_pair_contract="
            << gpr::PhaseTimers::pair_contraction_seconds
            << " pt_chart=" << gpr::PhaseTimers::chart_objective_seconds
            << " nchart=" << gpr::PhaseTimers::chart_objective_count
            << " chart_rows=" << gpr::PhaseTimers::chart_max_joint_rows
            << " pt_support=" << gpr::PhaseTimers::support_seconds
            << " nsupport=" << gpr::PhaseTimers::support_expansions
            << " pt_support_refit=" << gpr::PhaseTimers::support_refit_seconds
            << " nsupport_refit=" << gpr::PhaseTimers::support_refit_count
            << " pt_anchor_asm="
            << gpr::PhaseTimers::projection_assembly_seconds
            << " pt_anchor_factor="
            << gpr::PhaseTimers::projection_factor_seconds
            << " pt_anchor_cross=" << gpr::PhaseTimers::projection_cross_seconds
            << " pt_anchor_solve=" << gpr::PhaseTimers::projection_solve_seconds
            << " pt_anchor_schur=" << gpr::PhaseTimers::projection_schur_seconds
            << " nprojection=" << gpr::PhaseTimers::projection_count
            << " anchor_rows=" << gpr::PhaseTimers::projection_max_anchor_rows
            << " rss_peak_mb=" << gpr::PhaseTimers::rss_peak_mb
            << " rss_peak_phase=" << gpr::PhaseTimers::rss_peak_phase
            << " pt_pred=" << gpr::PhaseTimers::predict_seconds
            << " npred=" << gpr::PhaseTimers::predict_count
            << " gp_mean_total=" << gp_predict_mean_seconds_
            << " gp_variance_total=" << gp_predict_variance_seconds_
            << " gp_mode_total=" << gp_mode_seconds_
            << " pt_oracle=" << gpr::PhaseTimers::oracle_seconds << "\n";
        if (auto* tracker = gpr::track::activeRun()) {
            // The dimer's state at every outer boundary: where the midpoint
            // is, what the oracle said there, which way the lowest mode
            // points, and how far the surrogate's trial prediction was from
            // the measurement it was checked against.
            gpr::track::JsonRecord record;
            record.add("outer", static_cast<long>(outer_iter))
                .add("oracle_calls", static_cast<long>(getNumEvaluations()))
                .add("curvature", curvature)
                .add("force", forceNormForConvergence(middle_point))
                .add("trial_variance_calibration", trial_variance_calibration_)
                .add("trial_force_variance", last_trial_force_variance_)
                .add("positions",
                     Eigen::VectorXd(middle_point.R.row(0).transpose()))
                .add("orientation", Eigen::VectorXd(orient.row(0).transpose()));
            if (middle_point.G.rows() > 0)
                record.add("gradient",
                           Eigen::VectorXd(middle_point.G.row(0).transpose()));
            if (middle_point.E.size() > 0)
                record.add("energy", middle_point.E(0));
            tracker->appendRecord("dimer/outer", record);
            const long step = static_cast<long>(outer_iter);
            tracker->logMetric("dimer.force",
                               forceNormForConvergence(middle_point), step);
            tracker->logMetric("dimer.curvature", curvature, step);
            tracker->logMetric("dimer.oracle_calls",
                               static_cast<double>(getNumEvaluations()), step);
            tracker->logMetric("dimer.trial_variance_calibration",
                               trial_variance_calibration_, step);
            tracker->logMetric("dimer.seconds_objective",
                               gpr::PhaseTimers::objective_seconds, step);
            tracker->logMetric("dimer.seconds_gradient",
                               gpr::PhaseTimers::gradient_seconds, step);
            tracker->logMetric("dimer.seconds_correction",
                               gpr::PhaseTimers::correction_seconds, step);
            tracker->logMetric("dimer.seconds_residual",
                               gpr::PhaseTimers::residual_seconds, step);
            tracker->logMetric("dimer.seconds_condition",
                               gpr::PhaseTimers::condition_seconds, step);
            tracker->logMetric("dimer.seconds_predict",
                               gpr::PhaseTimers::predict_seconds, step);
            tracker->logMetric("dimer.seconds_oracle",
                               gpr::PhaseTimers::oracle_seconds, step);
            tracker->flush();
        }
        // The timers are per outer iteration, as in the band.
        gpr::PhaseTimers::reset();

        if (measured_rotation_pending) {
            bool certified =
                refineMeasuredMode(middle_point, orient, potential);
            if (external_terminal_certificate_)
                certified = terminalModeIsReady();
            curvature = latest_mode_curvature_;
            R_previous = middle_point.R;
            orient_previous = orient;
            refit_oracle_midpoint = middle_point;
            gpr::Observation measured_pair = middle_point;
            const bool has_image1 = image1.R.rows() > 0 &&
                                    image1.R.cols() == middle_point.R.cols() &&
                                    image1.G.rows() == image1.R.rows() &&
                                    image1.G.cols() == middle_point.R.cols() &&
                                    image1.G.allFinite();
            if (has_image1) measured_pair.append(image1);
            writeTraceFrame(measured_pair, "terminal_rotation",
                            static_cast<std::size_t>(outer_iter));
            ++measured_rotation_rounds_;
            log_man << "Measured terminal rotation: curvature " << curvature
                    << ", rotation angle " << final_rotation_omega_
                    << ", residual " << final_rotation_residual_
                    << ", fixed midpoint force "
                    << forceNormForConvergence(middle_point) << ".\n";
            // Krylov eigen-residuals need not decrease as their subspace
            // grows. Continue while the measured action supplies an
            // independent direction; an invariant or complete subspace
            // hands the sign question to the measured index stencil.
            const Eigen::VectorXd latest_action =
                last_measured_mode_action_.size() == middle_point.R.cols()
                    ? last_measured_mode_action_
                    : (has_image1
                           ? Eigen::VectorXd(
                                 (image1.G.row(0) - middle_point.G.row(0))
                                     .transpose() /
                                 dimer_sep)
                           : Eigen::VectorXd::Zero(middle_point.R.cols()));
            const bool can_expand =
                gpr::optim::measuredModeExpansion(measured_rotation_basis_,
                                                  measured_rotation_physical_,
                                                  latest_action)
                    .size() > 0;
            const bool negative_curvature =
                std::isfinite(curvature) && curvature < 0.0;
            const bool best_is_negative =
                std::isfinite(best_measured_rotation_curvature_) &&
                best_measured_rotation_curvature_ < 0.0;
            const bool improved =
                negative_curvature && std::isfinite(final_rotation_residual_) &&
                (!best_is_negative ||
                 final_rotation_residual_ < best_measured_rotation_residual_);
            // A resolvably negative measured curvature contradicts a recorded
            // index-zero expansion near this midpoint.
            if (negative_curvature &&
                curvature < -latest_mode_curvature_resolution_) {
                measured_index_zero_hessian_.resize(0, 0);
                measured_index_zero_midpoint_.resize(0, 0);
            }
            if (improved) {
                best_measured_rotation_residual_ = final_rotation_residual_;
                best_measured_rotation_angle_ = final_rotation_omega_;
                best_measured_rotation_curvature_ = curvature;
                best_measured_orientation_ = orient;
                best_measured_image1_ = image1;
            }
            if (!certified && negative_curvature && !can_expand &&
                best_measured_rotation_curvature_ < 0.0 &&
                best_measured_orientation_.size() == orient.size()) {
                orient = best_measured_orientation_;
                image1 = best_measured_image1_;
                curvature = best_measured_rotation_curvature_;
                latest_mode_curvature_ = curvature;
                final_rotation_omega_ = best_measured_rotation_angle_;
                final_rotation_residual_ = best_measured_rotation_residual_;
                measured_rotation_stationary_ = true;
                if (image1.R.rows() > 0 &&
                    image1.R.cols() == middle_point.R.cols())
                    updateLocation(orient, middle_point.R, image1.R);
                log_man << "Measured terminal rotation: "
                        << "the measured action has no independent direction"
                        << " after " << measured_rotation_rounds_
                        << " rounds (best residual "
                        << best_measured_rotation_residual_ << ", curvature "
                        << curvature
                        << "); resolving the index with the measured mode.\n";
                certified = true;
            }
            if (certified && isFinalConvergenceReached(
                                 middle_point, stop_citeria_dimer.force)) {
                if (image1.R.rows() > 0 &&
                    image1.R.cols() == middle_point.R.cols() &&
                    image1.E.rows() == image1.R.rows() &&
                    image1.G.rows() == image1.R.rows() &&
                    image1.G.cols() == middle_point.R.cols() &&
                    image1.E.allFinite() && image1.G.allFinite())
                    retainStructuralObservation(image1);
                synchronizeObservedData();
                gpr::Observation recovery;
                if (resolve_terminal_index(recovery)) {
                    curvature = latest_mode_curvature_;
                    if (!terminalModeIsReady()) {
                        continue;
                    }
                    R_latest_conv = middle_point.R;
                    orient_latest_conv = orient;
                    final_converged_ = true;
                    relaxation_termination_reason_ =
                        DimerRelaxationTerminationReason::ForceConverged;
                    break;
                }
                // An unmoved midpoint is not a measured escape.
                if (!dimerGeometriesCoincide(recovery.R, middle_point.R))
                    retain_measured_recovery(recovery);
                else
                    measured_rotation_pending = false;
            } else {
                // A positive Rayleigh value can mix stable and unstable
                // modes. Independent measured actions can resolve the sign.
                const bool positive_rotation_progress =
                    std::isfinite(curvature) && curvature >= 0.0 &&
                    can_expand && std::isfinite(final_rotation_omega_) &&
                    final_rotation_omega_ > stop_citeria_dimer.angle_rotation;
                measured_rotation_pending =
                    negative_curvature || positive_rotation_progress;
                if (measured_rotation_pending) continue;
                if (!can_expand) {
                    measured_index_zero_hessian_ =
                        gpr::optim::measuredIndexZeroHessian(
                            measured_rotation_basis_,
                            measured_rotation_physical_,
                            measured_rotation_actions_);
                    if (measured_index_zero_hessian_.size() > 0) {
                        measured_index_zero_midpoint_ = middle_point.R;
                        measured_index_zero_resolution_ =
                            gpr::optim::massWeightedMeasuredCurvatureResolution(
                                middle_point.R, atoms_config,
                                measured_rotation_basis_,
                                measured_rotation_actions_);
                        log_man << "Measured terminal rotation: the complete "
                                << measured_rotation_basis_.cols()
                                << "-direction expansion resolves no negative "
                                   "curvature at this midpoint.\n";
                    }
                }
                retainStructuralObservation(image1);
                synchronizeObservedData();
            }
        }

        const bool reinitialize_hyperparameters =
            (!uses_external_gp_ && !preserve_seed_kernel_ &&
             (!gpr_model->hasBeenOptimized() ||
              outer_iter < num_bigiter_initparam)) ||
            atoms_config.n_pt > gpr_model->getSexpAtCovarianceFunction()
                                    .getLengthScaleRef()
                                    .cols();
        if (measured_trial_refit_pending ||
            !hasOptimizedCurrentObservedData()) {
            refitGPRModel(reinitialize_hyperparameters, refit_oracle_midpoint,
                          orient, measured_trial_refit_pending);
            if (secant_config_.consistency_check)
                purchaseSecantConsistency(potential);
            measured_trial_refit_pending = false;
        } else if (profile_phase_timing_) {
            log_man << "GP optimize skipped: observation data unchanged.\n";
        }

        stop_dimer_gp = surrogateForceTolerance(middle_point);

        middle_point.R = middle_point_init.R;
        orient = orient_init_gpr;

        if (measured_recovery_pending) {
            middle_point = refit_oracle_midpoint;
            orient = orient_previous;
            R_previous.resize(0, 0);
            orient_previous.resize(0, 0);
            measured_recovery_pending = false;
        } else {
            defineStartPath(R_latest_conv, orient_latest_conv, orient_init_gpr,
                            outer_iter, R_previous, orient_previous,
                            middle_point, orient);
        }
        const gpr::Coord R_phase_start = middle_point.R;
        const bool second_negative_direction =
            resolveFlatResidualDirection(middle_point, orient, potential);
        // A burst keeps the axis of the path. Where a phase starts with a
        // second negative direction, that axis can select either of the two
        // modes, and the walk climbs back along the one it has just
        // descended. The band relaxes every direction across its tangent. It
        // takes the image back at the best midpoint the burst has measured.
        if (path_leashed_recovery && second_negative_direction) {
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::MeasuredHigherOrder;
            log_man << "Higher-order handback: the oracle measured a second "
                       "negative direction after "
                    << outer_iter
                    << " phases; aborting burst, handing back to NEB.\n";
            middle_point = best_oracle_midpoint;
            orient = best_oracle_orientation;
            break;
        }

        bool require_midpoint_oracle = false;
        curvature = performRotationAndTranslationWithGPR(
            stop_dimer_gp, middle_point, orient, R_latest_conv, R_previous,
            orient_latest_conv, orient_previous, R_new, num_esmax, num_es1,
            outer_iter, require_midpoint_oracle,
            outer_iter == 0 ? &first_surrogate_action_ : nullptr,
            /*stop_after_first_action=*/false, &accepted_oracle_midpoint);
        broadcastObservation(middle_point);
        broadcastDenseMatrix(orient);
        broadcastDenseMatrix(R_latest_conv);
        broadcastDenseMatrix(R_previous);
        broadcastDenseMatrix(orient_latest_conv);
        broadcastDenseMatrix(orient_previous);
        broadcastDenseMatrix(R_new);
        curvature = broadcastDouble(curvature);
        broadcastIndex(num_esmax);
        broadcastIndex(num_es1);
        require_midpoint_oracle = broadcastBool(require_midpoint_oracle);
        if (use_first_hssvd_mode_as_alignment_reference && orient.size() > 0 &&
            orient.allFinite()) {
            alignment_reference = orient;
            use_first_hssvd_mode_as_alignment_reference = false;
        }

        // Oracle the midpoint of this phase. A variance-gated skip is
        // not a degenerate probe (no oracle call was made), so it does
        // not advance the handback counter; only an actual EMD-rejected
        // oracle row does.
        gpr::Observation predicted_endpoint;
        predicted_endpoint.R = middle_point.R;
        calculateApproximatePotential(predicted_endpoint);
        gpr::Observation predicted_reference;
        if (!path_leashed_recovery) {
            // Freeze both model gradients before the trial is measured.
            predicted_reference.R = accepted_oracle_midpoint.R;
            calculateApproximatePotential(predicted_reference);
        }
        bool midpoint_appended = false;
        bool midpoint_from_surrogate =
            !require_midpoint_oracle &&
            maybeSkipAccurateViaVariance(middle_point);
        midpoint_from_surrogate = broadcastBool(midpoint_from_surrogate);
        bool midpoint_oracle_certified = !midpoint_from_surrogate;
        bool trial_failed = false;
        if (!midpoint_from_surrogate) {
            // Mean, variance and oracle force refer to the same endpoint.
            // Each surrogate step enforces its trial constraints before
            // the completed burst reaches this measurement boundary.
            gpr::Observation trial = middle_point;
            const auto evaluation =
                evaluateAccurateObservation(trial, potential);
            midpoint_appended = evaluation.appended;
            if (evaluation.measured) {
                middle_point = std::move(trial);
            } else {
                // A failed evaluation is a rejected trial: no row, the
                // accepted midpoint back, and a shorter next step, so the
                // surrogate does not propose the same geometry again.
                log_man << "Oracle trial SCF/potential failed; restoring "
                           "the last accepted midpoint.\n";
                const double displacement =
                    (trial.R - accepted_oracle_midpoint.R).norm();
                if (std::isfinite(displacement) && displacement > 0.0)
                    shrinkMeasuredTrialTrust(displacement,
                                             accepted_oracle_midpoint.R);
                middle_point = accepted_oracle_midpoint;
                midpoint_oracle_certified = false;
                trial_failed = true;
            }
        }
        midpoint_appended = broadcastBool(midpoint_appended);
        broadcastObservation(middle_point);
        synchronizeObservedData();

        bool rotation_uninformative =
            alignment_abort_tol_ > 0.0 &&
            !isRotationCurvatureInformative(curvature);
        const bool degenerate_midpoint_probe =
            shouldProbeImage1ForDegenerateMidpoint();

        bool final_force_converged =
            isFinalConvergenceReached(middle_point, stop_citeria_dimer.force);
        // Force convergence requests the terminal oracle stencil. A GP phase
        // can stop before computing curvature; only the measured pair below
        // determines whether the candidate has a negative saddle direction.
        if (midpoint_from_surrogate && final_force_converged) {
            log_man << "Final convergence certificate: confirming GP-filled "
                       "midpoint with accurate force.\n";
            const bool certificate_appended =
                evaluateAccurateEnergyAndForce(middle_point, potential);
            midpoint_oracle_certified = true;
            final_force_converged = isFinalConvergenceReached(
                middle_point, stop_citeria_dimer.force);
            if (!final_force_converged && !certificate_appended) {
                appendConvergenceCertificateObservation(middle_point);
            }
        }
        final_force_converged = broadcastBool(final_force_converged);
        broadcastObservation(middle_point);
        synchronizeObservedData();

        // Refit trust uses measured data at the trial, including a trial
        // rejected by the accepted-center policy. Surrogate-filled values
        // cannot establish agreement with the true surface.
        if (midpoint_oracle_certified) {
            recordPredictedMeasuredAgreement(predicted_endpoint, middle_point);
            refit_oracle_midpoint = middle_point;
        }

        const double trial_oracle_force = forceNormForConvergence(middle_point);
        bool energy_ceiling_rejected = false;
        if (midpoint_oracle_certified && final_force_converged &&
            std::isfinite(measured_energy_ceiling_) &&
            middle_point.E.size() > 0 && E_zero_level.size() > 0) {
            const double e_abs = middle_point.E(0, 0) + E_zero_level(0, 0);
            if (std::isfinite(e_abs) && e_abs > measured_energy_ceiling_) {
                log_man << "Measured-energy ceiling: the force-converged "
                           "midpoint at "
                        << e_abs << " eV lies above the ceiling "
                        << measured_energy_ceiling_
                        << " eV; not accepted as the sought saddle.\n";
                converged_above_energy_ceiling_ = true;
                energy_ceiling_rejected = true;
                final_force_converged = false;
            }
        }
        if (midpoint_oracle_certified && !final_force_converged &&
            abort_on_interatomic_collapse_ && ratio_at_limit > 0.0 &&
            std::isfinite(seed_min_interatomic_) &&
            seed_min_interatomic_ > 0.0) {
            aux::Distance distance;
            gpr::FieldMatrixd dist;
            distance.mindist_interatomic(middle_point.R, atoms_config, dist);
            const double dmin = dist.size() > 0
                                    ? dist.minCoeff()
                                    : std::numeric_limits<double>::quiet_NaN();
            if (std::isfinite(dmin) &&
                dmin < ratio_at_limit * seed_min_interatomic_) {
                log_man << "Interatomic collapse: measured midpoint's "
                           "shortest interatomic distance "
                        << dmin << " A below " << ratio_at_limit
                        << " x the seed's " << seed_min_interatomic_
                        << " A after " << outer_iter + 1
                        << " phases; the search left the channel, "
                           "aborting.\n";
                relaxation_termination_reason_ =
                    DimerRelaxationTerminationReason::InteratomicCollapse;
                break;
            }
        }
        const bool measured_descent_certified =
            midpoint_oracle_certified && std::isfinite(trial_oracle_force) &&
            trial_oracle_force < best_oracle_force;

        double phase_reference_alignment =
            std::numeric_limits<double>::quiet_NaN();
        if (orient.cols() > 0 && orient.cols() == alignment_reference.cols()) {
            const double dot = gpr::field::flatDot(orient, alignment_reference);
            const double norm_product =
                orient.norm() * alignment_reference.norm();
            if (std::isfinite(dot) && std::isfinite(norm_product) &&
                norm_product > 0.0) {
                phase_reference_alignment = std::abs(dot) / norm_product;
            }
        }

        // The history contains every measured phase, including a rejected
        // non-descent trial. Recovery consumers need its curvature and oracle
        // certificate even when the live midpoint is restored below.
        {
            DimerPhaseRecord rec;
            rec.position = middle_point.R;
            rec.gradient = middle_point.G;
            rec.energy =
                (middle_point.E.size() > 0) ? middle_point.E(0, 0) : 0.0;
            // The curvature of a failed trial belongs to the trial, not to
            // the accepted midpoint that stands in for it.
            rec.curvature = trial_failed
                                ? std::numeric_limits<double>::quiet_NaN()
                                : curvature;
            rec.reference_alignment = phase_reference_alignment;
            rec.oracle_certified = midpoint_oracle_certified;
            rec.measured_descent_certified = measured_descent_certified;
            phase_history_.push_back(rec);
        }

        if (energy_ceiling_rejected) {
            // Force stationarity cannot repair an incompatible energy
            // bound by taking more force-reduction steps. A measured
            // higher-index escape can change the stationary point; an
            // unresolved or index-one point belongs to path recovery.
            gpr::Observation recovery;
            if (want_second_negative_mode_ &&
                !resolve_terminal_index(recovery, false) &&
                !dimerGeometriesCoincide(recovery.R, middle_point.R)) {
                retain_measured_recovery(recovery);
                continue;
            }
            log_man << "Measured-energy ceiling: stationary candidate "
                       "requires path recovery.\n";
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::MeasuredNonDescent;
            break;
        }

        const DimerOracleProgressAction oracle_progress_action =
            selectDimerOracleProgressAction(
                path_leashed_recovery, midpoint_oracle_certified,
                progress_reference_force, trial_oracle_force);
        if (!final_force_converged &&
            oracle_progress_action ==
                DimerOracleProgressAction::RestoreBestAndHandBack) {
            log_man << "True-PES trust handback: measured force "
                    << trial_oracle_force << " regressed past reference force "
                    << progress_reference_force << " after " << outer_iter + 1
                    << " phases; restored best oracle midpoint for outer "
                       "path refresh.\n";
            middle_point = best_oracle_midpoint;
            orient = best_oracle_orientation;
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::MeasuredNonDescent;
            break;
        }
        if (measured_descent_certified) {
            best_oracle_force = trial_oracle_force;
            best_oracle_midpoint = middle_point;
            best_oracle_orientation = orient;
        }
        bool oracle_trial_requires_refit = false;
        if (midpoint_oracle_certified && !path_leashed_recovery) {
            double prediction_error = std::numeric_limits<double>::infinity();
            double measured_change = std::numeric_limits<double>::infinity();
            if (predicted_endpoint.G.rows() == middle_point.G.rows() &&
                predicted_endpoint.G.cols() == middle_point.G.cols() &&
                predicted_reference.G.rows() == middle_point.G.rows() &&
                predicted_reference.G.cols() == middle_point.G.cols() &&
                accepted_oracle_midpoint.G.rows() == middle_point.G.rows() &&
                accepted_oracle_midpoint.G.cols() == middle_point.G.cols() &&
                predicted_endpoint.G.allFinite() &&
                predicted_reference.G.allFinite() &&
                accepted_oracle_midpoint.G.allFinite()) {
                // Rejection and variance calibration judge the anchored
                // model that supplies the trial, including its measured
                // reference force. A constant GP bias cancels from a step.
                const Eigen::RowVectorXd prediction =
                    gpr::optim::consistentGradientPrediction(
                        accepted_oracle_midpoint.G.row(0),
                        predicted_reference.G.row(0),
                        predicted_endpoint.G.row(0));
                const Eigen::RowVectorXd error =
                    middle_point.G.row(0) - prediction;
                const gpr::Coord change =
                    middle_point.G - accepted_oracle_midpoint.G;
                prediction_error =
                    forceNormForConvergence(middle_point.R.row(0), error);
                measured_change = forceNormForConvergence(middle_point.R.row(0),
                                                          change.row(0));
            }
            const double reference_force =
                forceNormForConvergence(accepted_oracle_midpoint);
            const bool trial_moved = !dimerGeometriesCoincide(
                middle_point.R, accepted_oracle_midpoint.R);
            if (trial_moved && std::isfinite(prediction_error) &&
                std::isfinite(last_trial_force_variance_) &&
                last_trial_force_variance_ > 0.0) {
                trial_variance_calibration_ =
                    std::max(1.0, prediction_error * prediction_error /
                                      last_trial_force_variance_);
                log_man << "Trial variance calibration: prediction error "
                        << prediction_error << " against the stop variance "
                        << last_trial_force_variance_ << " gives "
                        << trial_variance_calibration_ << ".\n";
            }
            const double trial_force_sigma =
                std::isfinite(last_trial_force_variance_) &&
                        last_trial_force_variance_ > 0.0
                    ? std::sqrt(last_trial_force_variance_)
                    : 0.0;
            last_trial_force_variance_ =
                std::numeric_limits<double>::quiet_NaN();
            if (!final_force_converged && trial_moved &&
                dimerOracleTrialNeedsRefit(reference_force, trial_oracle_force,
                                           measured_change, prediction_error,
                                           stop_citeria_dimer.force)) {
                log_man << "GP trial requires refit: measured force "
                        << trial_oracle_force << " exceeds " << reference_force
                        << ", prediction error " << prediction_error
                        << ", measured force change " << measured_change
                        << "; retaining the observation and accepted center.\n";
                oracle_trial_requires_refit = true;
                // A rejected measured step requires a fit even when its
                // error lies inside a broad posterior uncertainty interval.
                measured_trial_refit_pending = true;
                const double displacement =
                    (middle_point.R - accepted_oracle_midpoint.R).norm();
                shrinkMeasuredTrialTrust(displacement,
                                         accepted_oracle_midpoint.R);
                if (measured_trial_trust_) {
                    const double held = rejectedTrialRadius(
                        measured_trial_trust_->radius(), displacement,
                        trial_force_sigma, curvature, prediction_error,
                        trial_oracle_force - reference_force,
                        pending_flat_direction_.size() > 0);
                    if (held > measured_trial_trust_->radius()) {
                        measured_trial_trust_->raiseCeiling(held);
                        measured_trial_trust_->initFromTrainingSpread(held);
                    }
                }
                log_man << "Measured trial trust: rejected displacement "
                        << displacement << ", radius "
                        << measured_trial_trust_->radius() << ".\n";
                middle_point = accepted_oracle_midpoint;
                R_previous = middle_point.R;
                orient_previous = orient;
            } else {
                if (measured_trial_trust_ && trial_moved) {
                    const Eigen::RowVectorXd consistent_gradient =
                        gpr::optim::consistentGradientPrediction(
                            accepted_oracle_midpoint.G.row(0),
                            predicted_reference.G.row(0),
                            predicted_endpoint.G.row(0));
                    const double predicted_force = forceNormForConvergence(
                        predicted_endpoint.R.row(0), consistent_gradient);
                    const double predicted_reduction =
                        reference_force * reference_force -
                        predicted_force * predicted_force;
                    const double actual_reduction =
                        reference_force * reference_force -
                        trial_oracle_force * trial_oracle_force;
                    const Eigen::RowVectorXd measured_force_change =
                        middle_point.G.row(0) -
                        accepted_oracle_midpoint.G.row(0);
                    const Eigen::RowVectorXd predicted_force_change =
                        predicted_endpoint.G.row(0) -
                        predicted_reference.G.row(0);
                    double rho = gpr::optim::gradientChangeAgreement(
                        measured_force_change, predicted_force_change);
                    const double displacement =
                        (middle_point.R - accepted_oracle_midpoint.R).norm();
                    if (displacement < 0.9 * measured_trial_trust_->radius() &&
                        rho > measured_trial_trust_->config().rho_grow)
                        rho = measured_trial_trust_->config().rho_grow;
                    const Eigen::RowVectorXd change_error =
                        measured_force_change - predicted_force_change;
                    const double change_error_norm = forceNormForConvergence(
                        middle_point.R.row(0), change_error);
                    const double change_force_scale =
                        dimerPosteriorActionForceScale(
                            reference_force, stop_citeria_dimer.force);
                    const double noise = gpr_model->getSigma2();
                    gpr::Coord change_variance = gpr::Coord::Constant(
                        1, middle_point.R.cols(), 2.0 * noise);
                    double change_force_variance = maxPredictiveForceVariance(
                        change_variance, convergence_force_norm);
                    // The likelihood floor alone can resolve agreement for
                    // tiny changes, without assembling a joint covariance.
                    // Larger discrepancies use the variance of the same
                    // difference whose mean supplies the radius agreement.
                    if (std::isfinite(noise) && noise >= 0.0 &&
                        change_error_norm <= change_force_scale &&
                        change_error_norm * change_error_norm >
                            change_force_variance) {
                        gpr::Coord queries(2, middle_point.R.cols());
                        queries.row(0) = accepted_oracle_midpoint.R.row(0);
                        queries.row(1) = middle_point.R.row(0);
                        const auto variance_start =
                            std::chrono::steady_clock::now();
                        try {
                            gpr::ScopedVarianceTimer variance_timer;
                            gpr::ScopedPredictTimer predict_timer;
                            gpr::EigenMatrix covariance;
                            gpr_model->calculateObservationPosteriorCovariance(
                                queries, covariance, false);
                            covariance *=
                                gpr_model->reportedVarianceCalibrationFactor();
                            change_variance.row(0) =
                                gpr::optim::gradientChangeVariance(
                                    covariance, queries.cols(), noise);
                            change_force_variance = maxPredictiveForceVariance(
                                change_variance, convergence_force_norm);
                        } catch (const std::exception& error) {
                            change_force_variance =
                                std::numeric_limits<double>::quiet_NaN();
                            log_man << "Force-change uncertainty unavailable: "
                                    << error.what() << ".\n";
                        }
                        const double variance_seconds =
                            std::chrono::duration<double>(
                                std::chrono::steady_clock::now() -
                                variance_start)
                                .count();
                        gp_predict_seconds_ += variance_seconds;
                        gp_predict_variance_seconds_ += variance_seconds;
                        ++gp_predict_calls_;
                        ++gp_predict_variance_calls_;
                    }
                    const bool calibrated =
                        std::isfinite(noise) && noise >= 0.0 &&
                        gpr::optim::measuredForceChangeCalibrated(
                            change_error_norm, change_force_variance,
                            change_force_scale);
                    rho = gpr::optim::measuredTrialTrustAgreement(
                        rho, calibrated, displacement,
                        measured_trial_trust_->radius(),
                        measured_trial_trust_->config().rho_grow);
                    measured_trial_trust_->updateRadiusFromRhoValue(rho);
                    const double energy_error =
                        predicted_endpoint.E.size() > 0 &&
                                middle_point.E.size() > 0
                            ? std::abs(predicted_endpoint.E(0, 0) -
                                       middle_point.E(0, 0))
                            : std::numeric_limits<double>::quiet_NaN();
                    const double length_scale = shortestKernelLengthScale();
                    const double energy_scale =
                        std::isfinite(change_force_scale) &&
                                std::isfinite(length_scale)
                            ? change_force_scale * length_scale
                            : std::numeric_limits<double>::quiet_NaN();
                    const double model_reach = modelAgreementTrustDistance(
                        transition_param.max_step_length, length_scale,
                        change_error_norm, change_force_scale, energy_error,
                        energy_scale);
                    // Open the radius to the length scale only after a
                    // descent the posterior already resolves. A short
                    // non-descent must not pin the ceiling, or the next
                    // clip sits on that sphere and is measured again.
                    const bool descended = std::isfinite(actual_reduction) &&
                                           actual_reduction > 0.0;
                    if (calibrated && descended && std::isfinite(model_reach) &&
                        model_reach > measured_trial_trust_->radius()) {
                        measured_trial_trust_->raiseCeiling(model_reach);
                        measured_trial_trust_->initFromTrainingSpread(
                            model_reach);
                    }
                    setMeasuredTrialAnchor(middle_point.R);
                    log_man << "Measured trial trust: accepted displacement "
                            << displacement << ", agreement " << rho
                            << ", calibrated " << calibrated
                            << ", change error " << change_error_norm
                            << ", change variance " << change_force_variance
                            << ", force scale " << change_force_scale
                            << ", predicted reduction " << predicted_reduction
                            << ", actual reduction " << actual_reduction
                            << ", radius " << measured_trial_trust_->radius()
                            << ".\n";
                }
                accepted_oracle_midpoint = middle_point;
            }
        }

        // A measured force above tolerance can expose a surrogate fixed
        // point. Its rescue proposal needs a true observation before another
        // relaxation, or the unchanged surrogate can undo the same step.
        const bool surrogate_did_not_move =
            R_phase_start.size() == middle_point.R.size() &&
            dimerGeometriesCoincide(R_phase_start, middle_point.R);
        const bool probe_coalesced = consecutive_degenerate_probes_ > 0;
        // A rejected trial must enter the refit with its measured row.
        // Restoring the accepted center does not establish a fixed point.
        if (!oracle_trial_requires_refit && midpoint_oracle_certified &&
            !final_force_converged &&
            (surrogate_did_not_move || probe_coalesced) &&
            middle_point.G.rows() > 0 &&
            middle_point.G.cols() == middle_point.R.cols() &&
            std::isfinite(curvature)) {
            gpr::LBFGSInfo step_info;
            resetTranslationHistory(step_info);
            step_info.num_cg_iter = middle_point.R.cols();
            step_info.num_lbfgs_iter = middle_point.R.cols();
            gpr::Coord R_step;
            translateDimer(middle_point, orient, middle_point, curvature,
                           step_info, R_step);
            if (R_step.size() == middle_point.R.size() && R_step.allFinite()) {
                (void)limitTranslation(middle_point.R, step_info, R_step);
                if (middle_point.R.cols() >= 6 &&
                    !retractTranslation(middle_point.R, R_step)) {
                    R_step = middle_point.R;
                }
            }
            if (R_step.size() == middle_point.R.size() && R_step.allFinite() &&
                !dimerGeometriesCoincide(R_step, middle_point.R)) {
                log_man << "Measured-force step: the surrogate "
                        << (surrogate_did_not_move
                                ? "converged without moving"
                                : "returned to a measured row")
                        << " while the oracle measured " << trial_oracle_force
                        << " at the midpoint; translated on the measured "
                           "force (curvature "
                        << curvature << ", displacement "
                        << (R_step - middle_point.R).norm() << ").\n";
                gpr::Observation rescue;
                rescue.R = R_step;
                // A band's burst starts its count anew only at a distinct
                // place. Rescue steps back and forth between known places
                // otherwise keep the image from the band for ever.
                const gpr::Index_t degenerate_probes =
                    handsBackDegenerateProbes() &&
                            nearestObservationDistance(rescue.R) <
                                effectiveEmdDedupThreshold()
                        ? consecutive_degenerate_probes_
                        : 0;
                // A distinct Cartesian rescue can be close in pair distance
                // while carrying unresolved bending-force information.
                evaluateAccurateEnergyAndForce(rescue, potential,
                                               /*apply_emd_dedup=*/false);
                broadcastObservation(rescue);
                synchronizeObservedData();
                refit_oracle_midpoint = rescue;
                R_previous = rescue.R;
                orient_previous = orient;
                consecutive_degenerate_probes_ = degenerate_probes;
                certificate_fixed_point_ = false;
                last_nonterminal_certificate_r_.resize(0);
            }
        }

        if (certificate_fixed_point_) {
            log_man << "Surrogate fixed point at outer " << outer_iter
                    << ": stopping the relaxation unconverged.\n";
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::MeasuredNonDescent;
            break;
        }
        bool final_image1_measured = false;
        if (final_force_converged) {
            // The midpoint's true force is already under the final tolerance.
            // Return that geometry. An image-1 sample or another refit would
            // be a force call the search no longer needs.
            R_latest_conv = middle_point.R;
            orient_latest_conv = orient;
            final_converged_ = true;
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::ForceConverged;
            log_man << "Final convergence obtained after " << outer_iter + 1
                    << " relaxation phases (total number of image evaluations: "
                    << getNumEvaluations()
                    << "). Returning the measured geometry.\n";
            break;
        }

        // AtomicGPDimer interleave. A GP-surrogate rotation that ends
        // with a non-negative (or non-finite) curvature carries no
        // usable rotational information: the rotation force is a finite
        // difference of the GP gradient across the dimer separation and
        // vanishes on a flat / over-smoothed surrogate, so the rotation
        // "converges" (omega < T_anglerot) onto its starting axis
        // without ever rotating. Spend one true evaluation at image 1 so
        // the next phase's rotation has a real curvature sample. The
        // image-1 row goes through the same EMD/IMSPE admission as every
        // steady-state oracle row: an EMD-distinct companion appends, an
        // EMD-near one folds its residual into the nearest
        // representative. An unconditional append here re-samples the
        // stuck region, grows the training set with rank-poor rows, and
        // resets the degenerate-probe counter that the burst handback
        // needs to fire.
        if (!final_image1_measured &&
            (evaluate_image1_each_phase_ || rotation_uninformative ||
             degenerate_midpoint_probe)) {
            if (degenerate_midpoint_probe) {
                log_man << "Degenerate-midpoint recovery: acquiring "
                           "structural image-1 probe.\n";
            }
            updateLocation(orient, middle_point.R, image1.R);
            const bool must_oracle_structural_image1 = !midpoint_appended;
            bool image1_from_surrogate =
                !must_oracle_structural_image1 &&
                maybeSkipAccurateViaVariance(
                    image1, DimerOracleProbeRole::StructuralImage1);
            image1_from_surrogate = broadcastBool(image1_from_surrogate);
            if (!image1_from_surrogate) {
                evaluateAccurateEnergyAndForce(image1, potential);
            }
            broadcastObservation(image1);
            synchronizeObservedData();
        }
        if (rotation_uninformative) {
            ++consecutive_uninformative_rotations_;
        } else {
            consecutive_uninformative_rotations_ = 0;
        }

        // OCI-NEB degenerate-probe handback. When successive burst
        // phases keep oracling EMD near-duplicate geometries, the dimer
        // is re-probing one region without gathering distinct data: the
        // GP has nothing new to condition on and SCG cannot move theta
        // usefully. Rather than thrash, abort the burst early and hand
        // control back to the NEB (the dimer can re-trigger later). This
        // is a Skipped-equivalent termination, alongside the alignment
        // and positive-curvature handback criteria; the OCI-NEB
        // controller restores the pre-burst CI position.
        if (!shouldAbortDegenerateProbeBurst() &&
            searchStalledOnDegenerateProbes()) {
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::DegenerateProbe;
            log_man << "Stopped the search: " << consecutive_degenerate_probes_
                    << " consecutive probes added no distinct observation "
                       "after "
                    << outer_iter + 1
                    << " relaxation phases; the surrogate cannot move the "
                       "dimer here. Not converged.\n";
            break;
        }
        if (shouldAbortDegenerateProbeBurst()) {
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::DegenerateProbe;
            log_man << "Degenerate-probe handback: "
                    << consecutive_degenerate_probes_
                    << " consecutive EMD near-duplicate probes after "
                    << outer_iter + 1
                    << " phases; aborting burst, handing back to NEB.\n";
            break;
        }

        // OCI-NEB uninformative-rotation handback. Successive phases
        // ending with a non-negative GP curvature -- each having already
        // spent a true image-1 evaluation -- mean those true samples
        // failed to expose a saddle mode: the dimer cannot resolve an
        // unstable direction at this geometry. Translating further would
        // follow a curvature-free surrogate off the reaction path (the
        // messy-PES failure mode). Abort the burst and hand control back
        // to the NEB, alongside the degenerate-probe and alignment
        // criteria.
        if (consecutive_uninformative_rotations_ >=
            kMaxUninformativeRotations) {
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::UninformativeRotation;
            log_man << "Uninformative-rotation handback: "
                    << consecutive_uninformative_rotations_
                    << " phases with no negative-curvature GP mode after "
                    << outer_iter + 1
                    << " phases; aborting burst, handing back to NEB.\n";
            break;
        }

        // OCI-NEB alignment-governed termination. The dimer axis stays
        // aligned with the active alignment reference; a low alignment
        // means the burst is following a different mode.
        if (alignment_abort_tol_ > 0.0 &&
            std::isfinite(phase_reference_alignment)) {
            // The controller suspends the band-tangent leash for this burst
            // only where the chain tangent is an unreliable saddle-mode seed:
            // the GP is over-confident-but-inaccurate at the CI, or the CI has
            // reached the adaptive acceptance threshold (it is close to
            // convergence). In that regime the true unstable mode legitimately
            // diverges from the coarse chain tangent, so aborting on alignment
            // discards a converging burst on a high-DOF system. Outside that
            // regime the leash holds, so a burst cannot wander onto a wrong
            // saddle.
            if (phase_reference_alignment < alignment_abort_tol_ &&
                !leash_relax_when_close_) {
                relaxation_termination_reason_ =
                    DimerRelaxationTerminationReason::AlignmentLoss;
                log_man << "Alignment-governed termination: |d.tau| = "
                        << phase_reference_alignment << " < "
                        << alignment_abort_tol_ << " after " << outer_iter + 1
                        << " phases.\n";
                break;
            }
        }
    }

    if (max_iter_new_pairs.outer > 0 &&
        outer_iter == max_iter_new_pairs.outer) {
        relaxation_termination_reason_ =
            DimerRelaxationTerminationReason::PhaseBudget;
        log_man << "Maximum number of outer iterations ("
                << max_iter_new_pairs.outer << ") reached.\n";
    }

    // A requested comparison that the search never formed is not a result.
    // Deferral while the posterior is still missing is retried here; a model
    // that still cannot act with its Hessian throws rather than returning.
    if (secant_config_.consistency_check && secant_hessian_.available() &&
        secant_pairs_checked_ == 0) {
        purchaseSecantConsistency(potential);
        if (secant_pairs_checked_ == 0)
            throw std::runtime_error(
                "secant consistency requested but GP Hessian action is "
                "unavailable");
    }

    return {curvature, orient};
}

void AtomicDimer::execute(pot::PotentialWrapper& general_potential)
{
    struct RequireImprovingFallback {
        gpr::GaussianProcessRegression* model = nullptr;
        bool prior = false;
        explicit RequireImprovingFallback(gpr::GaussianProcessRegression* gp)
            : model(gp)
        {
            if (model == nullptr) return;
            prior = model->requiresScgFallbackImprovement();
            model->setRequireScgFallbackImprovement(true);
        }
        ~RequireImprovingFallback()
        {
            if (model != nullptr)
                model->setRequireScgFallbackImprovement(prior);
        }
        RequireImprovingFallback(const RequireImprovingFallback&) = delete;
        RequireImprovingFallback& operator=(const RequireImprovingFallback&) =
            delete;
    } require_improving_fallback(gpr_model);

    gpr::Observation middle_point;

    gpr::Coord orient;
    std::chrono::duration<double> elp_time;
    auto start = std::chrono::steady_clock::now();
    std::pair<double, gpr::Coord> eigen_data;

    if (!isAtomsConfigurationCorrect()) {
        final_converged_ = false;
        relaxation_termination_reason_ =
            DimerRelaxationTerminationReason::InvalidAtomsConfiguration;
        log_man
            << "Error! The structure of atoms configuration is incorrect!\n";
        return;
    }
    // Curvature priors belong to one search. A higher-order restart carries
    // its negative subspace as a proposal for fresh measurements.
    last_certificate_hessian_.resize(0, 0);
    last_certificate_positions_.resize(0, 0);
    if (!higher_order_restart_) index_search_directions_.resize(0, 0);
    measured_negative_directions_.clear();
    measured_negative_reference_.resize(0, 0);
    // Restore the configured tolerance when a certificate tightened it.
    if (std::isfinite(last_certificate_force_target_))
        stop_citeria_dimer.force = configured_force_criterion_;
    last_certificate_force_target_ = std::numeric_limits<double>::infinity();
    final_converged_ = false;
    final_rotation_omega_ = std::numeric_limits<double>::quiet_NaN();
    final_rotation_residual_ = std::numeric_limits<double>::infinity();
    measured_rotation_rounds_ = 0;
    measured_rotation_basis_.resize(0, 0);
    measured_index_zero_midpoint_.resize(0, 0);
    measured_index_zero_hessian_.resize(0, 0);
    measured_rotation_stationary_ = false;
    best_measured_rotation_residual_ = std::numeric_limits<double>::infinity();
    best_measured_orientation_.resize(0, 0);
    latest_mode_curvature_ = 0.0;
    inexact_curvature_logged_ = false;
    phase_history_.clear();
    dedup_rejected_observations_ = 0;
    consecutive_degenerate_probes_ = 0;
    consecutive_uninformative_rotations_ = 0;

    gpr::coord::normalizeRow(orient_init, 0);
    middle_point.R = middle_point_init.R;
    orient = orient_init;

    force_stop_certified_ = false;
    force_stop_certificate_calls_ = 0;
    budget_stop_midpoint_ = gpr::Observation();
    budget_stop_orientation_.resize(0, 0);
    struct BudgetUnwinds {
        bool& flag;
        explicit BudgetUnwinds(bool& f) : flag(f)
        {
            flag = true;
        }
        ~BudgetUnwinds()
        {
            flag = false;
        }
    } budget_unwinds(oracle_budget_unwinds_);
    const auto restoreMeasuredState =
        [&](DimerRelaxationTerminationReason reason) {
            // The relaxation keeps its best measured midpoint and axis
            // together. A stop before the first oracle call has no energy or
            // gradient.
            const bool measured = budget_stop_midpoint_.R.size() > 0;
            if (measured) middle_point = budget_stop_midpoint_;
            final_converged_ = false;
            relaxation_termination_reason_ = reason;
            eigen_data.first = latest_mode_curvature_;
            eigen_data.second = measured ? budget_stop_orientation_ : orient;
            if (!middle_point.hasSurfaceShape(1, middle_point.R.cols())) {
                const double missing = std::numeric_limits<double>::quiet_NaN();
                middle_point.E.setConstant(1, 1, missing);
                middle_point.G.setConstant(1, middle_point.R.cols(), missing);
            }
        };
    try {
        // 1) Evaluate accurate energy E0 and force F0 at the middle point R0
        evaluateAccurateEnergyAndForceAtMidPoint(middle_point,
                                                 general_potential);

        // A midpoint already under the final tolerance needs no search; the
        // force-stop certificate below decides whether it is a saddle.
        const bool force_converged_at_start =
            isFinalConvergenceReached(middle_point, stop_citeria_dimer.force);
        if (force_converged_at_start) {
            final_converged_ = true;
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::ForceConverged;
            log_man << "Force below tolerance at the start ("
                    << getNumEvaluations()
                    << " image evaluations); certifying the measured "
                       "geometry.\n";
            eigen_data.first = latest_mode_curvature_;
            eigen_data.second = orient;
        } else {
            if (max_iter_init_rot.outer > 0) {
                // 3) Evaluate energy E1 and force F1 at R1
                updateLocation(orient, middle_point.R, image1.R);
                // Structural image-1 companion for the initial GP model:
                // never EMD-deduped.
                evaluateAccurateEnergyAndForce(image1, general_potential,
                                               /*apply_emd_dedup=*/false);

                // 5) Repeat initial rotations until rotational convergence
                performInitialRotations(middle_point, orient,
                                        general_potential);
            }

            if (max_iter_init_rot.outer == 0 &&
                (evaluate_image1_each_phase_ || all_obs.R.rows() < 2)) {
                updateLocation(orient, middle_point.R, image1.R);
                // Structural image-1 companion for the initial GP model:
                // never EMD-deduped.
                evaluateAccurateEnergyAndForce(image1, general_potential,
                                               /*apply_emd_dedup=*/false);
                log_man << "Evaluated image 1 of the dimer for the initial GP "
                           "model.\n";
            }

            eigen_data =
                performGPRIterations(middle_point, orient, general_potential);
        }
    } catch (const gpr::WallClockLimitReached&) {
        restoreMeasuredState(DimerRelaxationTerminationReason::WallClockLimit);
        log_man << "wall-clock limit reached; returning the best measured "
                   "state; not converged.\n";
    } catch (const OracleBudgetExhausted& stop) {
        restoreMeasuredState(DimerRelaxationTerminationReason::OracleBudget);
        log_man << "Stopped the search: " << stop.what()
                << "; not converged.\n";
    }

    assignFinalResults(middle_point, eigen_data);
    certifyExecuteForceStop(general_potential);

    if (debug_level == DEBUG_L1) {
        log_man << "\n";
        log_man << "Call statistics:\n";
        log_man << " General potential: " << getTotalForceCalls() << "\n";
        log_man << " GPR     potential: " << getTotalGPRForceCalls() << "\n";
        log_man << "\n";
    }

    elp_time = std::chrono::steady_clock::now() - start;
    log_man << "Elapsed time: " << elp_time.count() << "s\n";
    logPhaseTimingSummary(elp_time.count());
    if (middle_point_final.E.size() > 0) {
        std::ostringstream summary;
        const double energy_zero =
            (E_zero_level.size() > 0) ? E_zero_level(0, 0) : 0.0;
        double energy = getFinalEnergy() + energy_zero;
        writeDimerCampaignSummary(summary, energy, getConverged(), energy_zero);
        log_man << summary.str();
    }

    if (shouldLogDimerFinalState(debug_level)) {
        log_man << "Final midpoint positions:\n"
                << middle_point_final.R << '\n';
        log_man << "Final midpoint energy:\n" << middle_point_final.E << '\n';
        log_man << "Final midpoint gradient:\n" << middle_point_final.G << '\n';
    }
}

void AtomicDimer::setOtgpdSearch(bool enabled)
{
    otgpd_search_ = enabled;
    const auto memory = static_cast<std::size_t>(
        std::max<Eigen::Index>(1, middle_point_init.R.cols()));
    if (rgmin_trans_) rgmin_trans_->setOtgpdPolicy(enabled ? memory : 0);
    if (gpr_model != nullptr && !uses_external_gp_)
        gpr_model->setOtgpdFit(enabled);
}

void AtomicDimer::fitOtgpdModel(bool reseed)
{
    gpr_model->setHyperparameters(all_obs, atoms_config, reseed, true, true);
    optimizeGPRModel();
}

bool AtomicDimer::rotateOtgpdDimer(double stop_criteria, gpr::Coord& orient,
                                   gpr::LBFGSInfo& rot_info,
                                   gpr::Observation& middle_point,
                                   gpr::Observation& approx_obs)
{
    if (isApproximateRotationalConvergenceReached(orient, approx_obs,
                                                  stop_criteria))
        return true;
    const gpr::Coord before = orient;
    if (rotateDimer(stop_criteria, orient, rot_info, middle_point, approx_obs))
        return true;
    // The published rotation ended on an empty image in the same way.
    return finiteDifferenceRotationWasRefused(stop_criteria, false, orient,
                                              before);
}

double AtomicDimer::performOtgpdRelaxation(
    double stop_dimer_gp, gpr::Observation& middle_point, gpr::Coord& orient,
    gpr::Coord& R_latest_conv, gpr::Coord& R_previous,
    gpr::Coord& orient_latest_conv, gpr::Coord& orient_previous,
    gpr::Coord& R_new, gpr::Index_t& num_esmax, gpr::Index_t& num_es1,
    size_t outer_iter_idx)
{
    gpr::LBFGSInfo rot_info;
    gpr::LBFGSInfo trans_info;
    gpr::Observation approx_obs;
    gpr::Coord temp;
    double curvature = 0.;
    surrogate_spectrum_.valid = false;
    index_one_clamped_modes_.clear();
    resetTranslationHistory(trans_info);
    const auto keep_stop_point = [&]() {
        if (!assume_many_iterations) {
            R_previous = middle_point.R;
            orient_previous = orient;
        }
        ++num_esmax;
    };

    for (gpr::Index_t inner_iter = 0;
         gpr::iterationAllowedByLimit(inner_iter, max_iter_new_pairs.inner);
         ++inner_iter) {
        requireWallClock();
        log_man << " Inner relaxation iteration: " << inner_iter << "\n";
        approx_obs.R = middle_point.R;
        updateLocation(orient, middle_point.R, temp);
        gpr::field::appendRows(approx_obs.R, temp);
        calculateApproximatePotential(approx_obs);

        if (approx_obs.G.row(0).cwiseAbs().maxCoeff() < stop_dimer_gp) {
            R_latest_conv = middle_point.R;
            orient_latest_conv = orient;
            log_man << "Stopped relaxation phase: converged after "
                    << inner_iter + 1 << " inner iterations.\n";
            break;
        }
        if (inner_iter == max_iter_new_pairs.inner - 1) {
            keep_stop_point();
            log_man << "Stopped relaxation phase: maximum number of inner "
                       "iterations "
                    << inner_iter + 1 << " reached.\n";
            break;
        }

        rot_info.clear();
        rot_info.num_cg_iter = middle_point.R.cols();
        rot_info.num_lbfgs_iter = middle_point.R.cols();
        for (gpr::Index_t rotation = 0; rotation < max_iter_relax_rot.inner;
             ++rotation) {
            requireWallClock();
            log_man << "  Inner rotational iteration: " << rotation << "\n";
            if (rotateOtgpdDimer(stop_citeria_gpr.angle_rotation, orient,
                                 rot_info, middle_point, approx_obs))
                break;
        }
        curvature = calculateCurvature(orient, approx_obs, false);
        R_new = middle_point.R;
        if (std::isfinite(curvature))
            translateDimer(middle_point, orient, approx_obs, curvature,
                           trans_info, R_new);
        if (!std::isfinite(curvature) || !R_new.allFinite()) {
            log_man << "Stopped relaxation phase: non-finite curvature ("
                    << curvature
                    << ") or non-finite step from the GP surrogate after "
                    << inner_iter + 1 << " inner iterations.\n";
            keep_stop_point();
            break;
        }

        if (limitTranslationGeometry(middle_point.R, trans_info, R_new)) {
            log_man << "Warning: the step length of inner iteration "
                    << inner_iter + 1 << " limited.\n";
        }
        if (inner_iter > 0 &&
            isInterAtomicDistanceTooBig(R_new, all_obs.R, num_es1)) {
            log_man << "Stopped the relaxation phase after " << inner_iter + 1
                    << " inner iterations: inter-atomic distance changes too"
                       " much compared to 'nearest' observed data point.\n";
            break;
        }
        middle_point.R = R_new;
        if (debug_level == DEBUG_L3) writeLatticeData(middle_point);
        writeTraceFrame(middle_point, "inner_loop", inner_iter);
    }
    if (debug_level == DEBUG_L2) writeLatticeData(middle_point);
    writeTraceFrame(middle_point, "outer_loop", outer_iter_idx);
    return curvature;
}

std::pair<double, gpr::Coord> AtomicDimer::performOtgpdIterations(
    gpr::Observation& middle_point, gpr::Coord& orient,
    pot::PotentialWrapper& potential)
{
    const gpr::Coord orient_init_gpr = orient;
    gpr::Coord R_previous;
    gpr::Coord R_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord R_new;
    gpr::Index_t outer_iter;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;
    double curvature = 0.;

    converged_above_energy_ceiling_ = false;
    measured_trial_trust_.reset();
    measured_trial_anchor_.resize(0, 0);
    first_surrogate_action_ = {};
    relaxation_termination_reason_ =
        DimerRelaxationTerminationReason::Unspecified;
    budget_stop_midpoint_ = middle_point;
    budget_stop_orientation_ = orient;
    totalIterations = 0;

    for (outer_iter = 0;
         dimerPhaseBudgetAllows(outer_iter, max_iter_new_pairs.outer);
         ++outer_iter) {
        requireWallClock();
        if (oracleBudgetSpent()) {
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::OracleBudget;
            log_man << "Stopped the search: the oracle budget of "
                    << max_oracle_calls_ << " calls is spent ("
                    << getNumEvaluations() << " used) after " << outer_iter
                    << " relaxation phases; not converged.\n";
            break;
        }
        totalIterations = outer_iter + 1;
        log_man << "Outer relaxation iteration: " << outer_iter << "\n";

        fitOtgpdModel(outer_iter < 1 ||
                      atoms_config.n_pt >
                          gpr_model->getSexpAtCovarianceFunction()
                              .getLengthScaleRef()
                              .size());
        const double stop_dimer_gp = surrogateForceTolerance(middle_point);
        const double force_before = forceNormForConvergence(middle_point);

        defineStartPath(R_latest_conv, orient_latest_conv, orient_init_gpr,
                        outer_iter, R_previous, orient_previous, middle_point,
                        orient);

        curvature = performOtgpdRelaxation(
            stop_dimer_gp, middle_point, orient, R_latest_conv, R_previous,
            orient_latest_conv, orient_previous, R_new, num_esmax, num_es1,
            outer_iter);
        broadcastObservation(middle_point);
        broadcastDenseMatrix(orient);
        broadcastDenseMatrix(R_latest_conv);
        broadcastDenseMatrix(R_previous);
        broadcastDenseMatrix(orient_latest_conv);
        broadcastDenseMatrix(orient_previous);
        curvature = broadcastDouble(curvature);
        latest_mode_curvature_ = curvature;

        const auto evaluation = evaluateAccurateObservation(
            middle_point, potential, /*apply_emd_dedup=*/false);
        if (!broadcastBool(evaluation.measured)) {
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::MeasuredNonDescent;
            log_man << "Stopped the search: the oracle failed at the "
                       "midpoint after "
                    << outer_iter + 1 << " relaxation phases; not converged.\n";
            middle_point = budget_stop_midpoint_;
            orient = budget_stop_orientation_;
            break;
        }
        broadcastObservation(middle_point);
        synchronizeObservedData();
        budget_stop_midpoint_ = middle_point;
        budget_stop_orientation_ = orient;

        DimerPhaseRecord record;
        record.position = middle_point.R;
        record.gradient = middle_point.G;
        record.energy = middle_point.E(0, 0);
        record.curvature = curvature;
        const double norms = orient.norm() * orient_init_gpr.norm();
        if (norms > 0.0)
            record.reference_alignment =
                std::abs(gpr::field::flatDot(orient, orient_init_gpr)) / norms;
        record.oracle_certified = true;
        record.measured_descent_certified =
            forceNormForConvergence(middle_point) < force_before;
        phase_history_.push_back(record);

        if (isFinalConvergenceReached(middle_point, stop_citeria_dimer.force)) {
            final_converged_ = true;
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::ForceConverged;
            log_man << "Final convergence obtained after " << outer_iter + 1
                    << " relaxation phases (total number of image evaluations: "
                    << getNumEvaluations() << ").\n";
            break;
        }
        if (evaluate_image1_each_phase_) {
            updateLocation(orient, middle_point.R, image1.R);
            evaluateAccurateEnergyAndForce(image1, potential,
                                           /*apply_emd_dedup=*/false);
            broadcastObservation(image1);
            synchronizeObservedData();
        }
    }

    if (max_iter_new_pairs.outer > 0 &&
        outer_iter == max_iter_new_pairs.outer) {
        relaxation_termination_reason_ =
            DimerRelaxationTerminationReason::PhaseBudget;
        log_man << "Maximum number of outer iterations ("
                << max_iter_new_pairs.outer << ") reached.\n";
    }
    return {curvature, orient};
}

void AtomicDimer::stopForWallClockLimit()
{
    if (budget_stop_midpoint_.R.size() > 0) {
        middle_point_final = budget_stop_midpoint_;
        orient_final = budget_stop_orientation_;
    }
    final_converged_ = false;
    relaxation_termination_reason_ =
        DimerRelaxationTerminationReason::WallClockLimit;
}

} /* namespace atmd */
