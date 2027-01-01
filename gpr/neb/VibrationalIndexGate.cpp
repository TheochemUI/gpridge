// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "gpr/neb/VibrationalIndexGate.h"

#include <chrono>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <utility>

#include "gpr/neb/ClimbingBarrier.h"
#include "gpr/neb/OracleStencil.h"
#include "gpr/neb/RgsaddleClient.h"
#include "gpr/optimization/CartesianMasses.h"
#include "gpr/optimization/PhysicalCurvatureBasis.h"
#include "gpr/optimization/StencilIndex.h"
#include "structures/Structures.h"

namespace gpr::neb {
namespace {

struct Frame {
    Eigen::VectorXd masses;
    Eigen::VectorXi frozen;
    const Eigen::VectorXi* frozen_ptr = nullptr;
    bool anchored = false;
    bool periodic = false;
    bool usable = false;

    // frozen_ptr aliases this object's frozen vector. Copy and move rebind
    // it so a returned Frame does not keep the callee's address.
    Frame() = default;

    Frame(const Frame& other)
        : masses(other.masses),
          frozen(other.frozen),
          anchored(other.anchored),
          periodic(other.periodic),
          usable(other.usable)
    {
        frozen_ptr = other.frozen_ptr == nullptr ? nullptr : &frozen;
    }

    Frame& operator=(const Frame& other)
    {
        if (this == &other) return *this;
        masses = other.masses;
        frozen = other.frozen;
        anchored = other.anchored;
        periodic = other.periodic;
        usable = other.usable;
        frozen_ptr = other.frozen_ptr == nullptr ? nullptr : &frozen;
        return *this;
    }

    Frame(Frame&& other)
        : masses(std::move(other.masses)),
          frozen(std::move(other.frozen)),
          anchored(other.anchored),
          periodic(other.periodic),
          usable(other.usable)
    {
        frozen_ptr = other.frozen_ptr == nullptr ? nullptr : &frozen;
        other.frozen_ptr = nullptr;
    }

    Frame& operator=(Frame&& other)
    {
        if (this == &other) return *this;
        masses = std::move(other.masses);
        frozen = std::move(other.frozen);
        anchored = other.anchored;
        periodic = other.periodic;
        usable = other.usable;
        frozen_ptr = other.frozen_ptr == nullptr ? nullptr : &frozen;
        other.frozen_ptr = nullptr;
        return *this;
    }
};

/// The frame's stencil directions. Full is every coordinate. Vibrational
/// is the complement of a free geometry, every coordinate of an anchored
/// one, and the moving coordinates when the row also holds frozen atoms.
Eigen::MatrixXd stencilDirections(const Frame& frame,
                                  const Eigen::VectorXd& positions,
                                  gpr::optim::VibrationalStencil mode)
{
    return gpr::optim::stencilDirectionsForMode(mode, positions, frame.masses,
                                                frame.periodic, frame.anchored,
                                                frame.frozen_ptr);
}

/// The spectrum of a measured Hessian in the frame. Frozen atoms hold the
/// geometry and have no mode of their own, whatever the stencil displaced.
gpr::optim::StencilIndex stencilIndex(const Frame& frame,
                                      const Eigen::MatrixXd& columns,
                                      const Eigen::VectorXd& positions,
                                      const Eigen::MatrixXd& directions)
{
    return detail::frameIndex(columns, positions, frame.masses,
                              frame.frozen_ptr, frame.anchored, &directions);
}

Frame frameFor(const Eigen::VectorXd& positions,
               const gpr::AtomsConfiguration* atoms)
{
    Frame frame;
    const Eigen::Index dof = positions.size();
    if (dof <= 0 || dof % 3 != 0 || !positions.allFinite()) return frame;
    const Eigen::Index n_here = dof / 3;
    frame.masses = Eigen::VectorXd::Ones(n_here);
    if (atoms == nullptr) {
        frame.usable = true;
        return frame;
    }
    const Eigen::Index n_total = atoms->is_frozen.size();
    bool any_frozen = false;
    if (n_total > 0) {
        for (Eigen::Index atom = 0; atom < n_total; ++atom) {
            if (*(atoms->is_frozen.data() + atom) != MOVING_ATOM)
                any_frozen = true;
        }
    }
    try {
        if (any_frozen && n_here < n_total) {
            frame.masses = gpr::optim::movingAtomicMasses(*atoms, n_here);
            frame.anchored = true;
        } else if (atoms->atomic_masses.size() == n_here) {
            frame.masses = atoms->atomic_masses;
        } else if (n_total == n_here &&
                   atoms->atomic_masses.size() == n_total) {
            frame.masses = atoms->atomic_masses;
        }
    } catch (const std::invalid_argument&) {
        frame.masses = Eigen::VectorXd::Ones(n_here);
    }
    if (frame.masses.size() != n_here || !frame.masses.allFinite() ||
        (frame.masses.array() <= 0.0).any()) {
        frame.masses = Eigen::VectorXd::Ones(n_here);
    }
    if (any_frozen && n_here == n_total) {
        frame.frozen.resize(n_here);
        for (Eigen::Index atom = 0; atom < n_here; ++atom) {
            frame.frozen(atom) =
                *(atoms->is_frozen.data() + atom) == MOVING_ATOM ? 0 : 1;
        }
        frame.frozen_ptr = &frame.frozen;
    }
    frame.periodic = gpr::geometry::cellIsMicLattice(atoms->cell);
    frame.usable = true;
    return frame;
}

Eigen::MatrixXd surrogateHessian(gpr::GaussianProcessRegression& gp,
                                 const Eigen::VectorXd& positions)
{
    Eigen::MatrixXd hessian;
    if (!gp.calculateMeanHessian(positions.transpose(), hessian)) return {};
    return hessian;
}

double energyVariance(gpr::GaussianProcessRegression& gp,
                      const Eigen::VectorXd& positions)
{
    gpr::Observation probe;
    probe.R.resize(1, positions.size());
    probe.R.row(0) = positions.transpose();
    gp.calculateVarianceDispatched(probe);
    return probe.E.size() > 0 ? probe.E(0, 0)
                              : std::numeric_limits<double>::infinity();
}

VibrationalIndexDecision fromMeasurement(
    const VibrationalIndexMeasurement& measured, const char* source,
    int true_calls, double variance, double threshold)
{
    VibrationalIndexDecision decision;
    decision.checked = measured.measured;
    decision.accept = measured.measured && measured.pass;
    decision.source = source;
    decision.true_calls = true_calls;
    decision.negative = measured.negative;
    decision.unresolved = measured.unresolved;
    decision.resolution = measured.resolution;
    decision.curvatures = measured.curvatures;
    decision.variance = variance;
    decision.variance_threshold = threshold;
    decision.step = measured.step;
    return decision;
}

struct ProjectedLanczosCtx {
    const Eigen::VectorXd* center = nullptr;
    const Eigen::VectorXd* inv_root = nullptr;
    const Eigen::MatrixXd* basis = nullptr;
    const Eigen::VectorXd* g0_vib = nullptr;
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>* force =
        nullptr;
    const detail::LanczosForceBatchFn* force_batch = nullptr;
    gpr::GaussianProcessRegression* hvp_gp = nullptr;
    const NEBHvpOracle* hvp_oracle = nullptr;
    const NEBHvpBatchOracle* hvp_batch_oracle = nullptr;
    Eigen::Index n_vib = 0;
    double pad_curv = 1.0e4;
    int calls = 0;
    std::exception_ptr exception;
};

Eigen::VectorXd evaluateRootHvp(const Eigen::VectorXd& pos,
                                const Eigen::VectorXd& dir,
                                const NEBHvpOracle& hvp)
{
    const Eigen::VectorXd p = detail::broadcastRootVector(pos);
    const Eigen::VectorXd d = detail::broadcastRootVector(dir);
    int rank = 0;
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        int mpi_down = 0;
        MPI_Finalized(&mpi_down);
        if (!mpi_down) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    }
#endif
    Eigen::VectorXd local_hv;
    if (rank == 0) {
        try {
            local_hv = hvp(p, d);
        } catch (...) {
            local_hv.resize(0);
        }
    }
    return detail::broadcastRootVector(local_hv);
}

Eigen::MatrixXd evaluateRootHvpBatch(const Eigen::VectorXd& pos,
                                     const Eigen::MatrixXd& dirs,
                                     const NEBHvpBatchOracle& hvp_batch)
{
    const Eigen::VectorXd p = detail::broadcastRootVector(pos);
    const Eigen::MatrixXd D = detail::broadcastRootArray(dirs);
    int rank = 0;
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        int mpi_down = 0;
        MPI_Finalized(&mpi_down);
        if (!mpi_down) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    }
#endif
    Eigen::MatrixXd local_hv;
    if (rank == 0) {
        try {
            local_hv = hvp_batch(p, D);
        } catch (...) {
            local_hv.resize(0, 0);
        }
    }
    return detail::broadcastRootArray(local_hv);
}

rgsaddle_status_t projectedLanczosSurfaceCallback(
    void* user, rgsaddle_surface_request_t* req) noexcept
{
    auto* ctx = static_cast<ProjectedLanczosCtx*>(user);
    const bool has_force =
        ctx != nullptr && ctx->force != nullptr &&
        static_cast<bool>(*ctx->force);
    const bool has_batch =
        ctx != nullptr && ctx->force_batch != nullptr &&
        static_cast<bool>(*ctx->force_batch);
    if (!ctx || !ctx->center || !ctx->inv_root || !ctx->basis || !ctx->g0_vib ||
        (!has_force && !has_batch) || !req || !req->positions ||
        !req->energies || !req->gradients || req->n_images <= 0 ||
        req->n_atoms <= 0)
        return RGSADDLE_NULL_SESSION;
    if (req->version.major != RGSADDLE_ABI_MAJOR) return RGSADDLE_ABI_MISMATCH;
    const int64_t rows =
        (req->flags & RGSADDLE_REQ_ONE_IMAGE) ? 1 : req->n_images;
    const Eigen::Index n_pad = static_cast<Eigen::Index>(3 * req->n_atoms);
    const Eigen::Index n_vib = ctx->n_vib;
    const Eigen::Index dof = ctx->center->size();
    if (n_vib <= 0 || n_pad < n_vib || ctx->basis->rows() != dof ||
        ctx->basis->cols() != n_vib || ctx->inv_root->size() != dof ||
        ctx->g0_vib->size() != n_vib)
        return RGSADDLE_SHAPE;
    try {
        std::vector<int64_t> displaced_rows;
        std::vector<Eigen::VectorXd> displaced_points;
        displaced_rows.reserve(static_cast<std::size_t>(rows));
        displaced_points.reserve(static_cast<std::size_t>(rows));
        std::vector<Eigen::VectorXd> reduced_grads(
            static_cast<std::size_t>(rows), Eigen::VectorXd::Zero(n_pad));
        for (int64_t r = 0; r < rows; ++r) {
            const Eigen::Map<const Eigen::VectorXd> y(
                req->positions + r * n_pad, n_pad);
            if (!y.allFinite()) return RGSADDLE_NON_FINITE;
            auto& g_red = reduced_grads[static_cast<std::size_t>(r)];
            const auto y_vib = y.head(n_vib);
            const double y_norm = y.norm();
            if (y_vib.norm() <= 1.0e-12 * y_norm) {
                g_red.head(n_vib) = *ctx->g0_vib;
            } else {
                Eigen::VectorXd point =
                    *ctx->center +
                    ctx->inv_root->cwiseProduct((*ctx->basis) * y_vib);
                if (!point.allFinite()) return RGSADDLE_NON_FINITE;
                displaced_rows.push_back(r);
                displaced_points.push_back(std::move(point));
            }
            if (n_pad > n_vib) {
                g_red.tail(n_pad - n_vib) =
                    ctx->pad_curv * y.tail(n_pad - n_vib);
            }
        }
        const auto n_disp = static_cast<Eigen::Index>(displaced_rows.size());
        if (n_disp > 0) {
            if (has_batch) {
                Eigen::MatrixXd batch_points(dof, n_disp);
                for (Eigen::Index k = 0; k < n_disp; ++k) {
                    batch_points.col(k) =
                        displaced_points[static_cast<std::size_t>(k)];
                }
                ctx->calls += static_cast<int>(n_disp);
                const Eigen::MatrixXd grads = (*ctx->force_batch)(batch_points);
                if (grads.rows() != n_disp || grads.cols() != dof ||
                    !grads.allFinite())
                    return RGSADDLE_SURFACE_FAILED;
                for (Eigen::Index k = 0; k < n_disp; ++k) {
                    const int64_t r =
                        displaced_rows[static_cast<std::size_t>(k)];
                    reduced_grads[static_cast<std::size_t>(r)].head(n_vib) =
                        ctx->basis->transpose() *
                        ctx->inv_root->cwiseProduct(grads.row(k).transpose());
                }
            } else {
                for (Eigen::Index k = 0; k < n_disp; ++k) {
                    ctx->calls += 1;
                    const Eigen::VectorXd grad = (*ctx->force)(
                        displaced_points[static_cast<std::size_t>(k)]);
                    if (grad.size() != dof || !grad.allFinite())
                        return RGSADDLE_SURFACE_FAILED;
                    const int64_t r =
                        displaced_rows[static_cast<std::size_t>(k)];
                    reduced_grads[static_cast<std::size_t>(r)].head(n_vib) =
                        ctx->basis->transpose() *
                        ctx->inv_root->cwiseProduct(grad);
                }
            }
        }
        for (int64_t r = 0; r < rows; ++r) {
            req->energies[r] = 0.0;
            std::copy_n(reduced_grads[static_cast<std::size_t>(r)].data(),
                        n_pad, req->gradients + r * n_pad);
        }
        return RGSADDLE_OK;
    } catch (...) {
        ctx->exception = std::current_exception();
        return RGSADDLE_SURFACE_FAILED;
    }
}

int projectedLanczosHvpBatchCallback(void* user, int64_t n_dirs, int64_t n_dof,
                                     const double* position,
                                     const double* directions,
                                     double* actions) noexcept
{
    auto* ctx = static_cast<ProjectedLanczosCtx*>(user);
    const bool has_oracle_hvp =
        ctx != nullptr && ctx->hvp_oracle != nullptr &&
        static_cast<bool>(*ctx->hvp_oracle);
    const bool has_batch_hvp =
        ctx != nullptr && ctx->hvp_batch_oracle != nullptr &&
        static_cast<bool>(*ctx->hvp_batch_oracle);
    if (!ctx || !ctx->center || !ctx->inv_root || !ctx->basis ||
        (ctx->hvp_gp == nullptr && !has_oracle_hvp && !has_batch_hvp) ||
        n_dirs < 0 || n_dof < 1 || position == nullptr)
        return RGSADDLE_INVALID_PARAMETER;
    if (n_dirs == 0) return RGSADDLE_OK;
    if (directions == nullptr || actions == nullptr)
        return RGSADDLE_INVALID_PARAMETER;
    const Eigen::Index n_pad = static_cast<Eigen::Index>(n_dof);
    const Eigen::Index n_vib = ctx->n_vib;
    const Eigen::Index dof = ctx->center->size();
    if (n_vib <= 0 || n_pad < n_vib || ctx->basis->rows() != dof ||
        ctx->basis->cols() != n_vib || ctx->inv_root->size() != dof)
        return RGSADDLE_SHAPE;
    try {
        std::vector<int64_t> active_rows;
        std::vector<double> active_norms;
        std::vector<Eigen::VectorXd> active_dirs;
        active_rows.reserve(static_cast<std::size_t>(n_dirs));
        active_norms.reserve(static_cast<std::size_t>(n_dirs));
        active_dirs.reserve(static_cast<std::size_t>(n_dirs));
        std::vector<Eigen::VectorXd> reduced_actions(
            static_cast<std::size_t>(n_dirs), Eigen::VectorXd::Zero(n_pad));
        for (int64_t r = 0; r < n_dirs; ++r) {
            const Eigen::Map<const Eigen::VectorXd> v(directions + r * n_pad,
                                                      n_pad);
            if (!v.allFinite()) return RGSADDLE_NON_FINITE;
            auto& a_red = reduced_actions[static_cast<std::size_t>(r)];
            const double v_norm = v.norm();
            if (v.head(n_vib).norm() > 1.0e-12 * v_norm) {
                const Eigen::VectorXd d_cart =
                    ctx->inv_root->cwiseProduct((*ctx->basis) * v.head(n_vib));
                const double d_norm = d_cart.norm();
                if (d_norm > 0.0) {
                    if (!std::isfinite(d_norm)) return RGSADDLE_NON_FINITE;
                    active_rows.push_back(r);
                    active_norms.push_back(d_norm);
                    active_dirs.push_back(d_cart / d_norm);
                }
            }
            if (n_pad > n_vib) {
                a_red.tail(n_pad - n_vib) =
                    ctx->pad_curv * v.tail(n_pad - n_vib);
            }
        }
        const auto n_active = static_cast<Eigen::Index>(active_rows.size());
        if (n_active > 0) {
            if (ctx->hvp_gp != nullptr) {
                gpr::Coord at_pos(1, dof);
                at_pos.row(0) = ctx->center->transpose();
                Eigen::VectorXd hv;
                for (Eigen::Index k = 0; k < n_active; ++k) {
                    if (!ctx->hvp_gp->calculateMeanHessianVectorDispatched(
                            at_pos, active_dirs[static_cast<std::size_t>(k)],
                            hv))
                        return RGSADDLE_SURFACE_FAILED;
                    if (hv.size() != dof || !hv.allFinite())
                        return RGSADDLE_NON_FINITE;
                    const int64_t r = active_rows[static_cast<std::size_t>(k)];
                    const double d_norm =
                        active_norms[static_cast<std::size_t>(k)];
                    reduced_actions[static_cast<std::size_t>(r)].head(n_vib) =
                        d_norm * (ctx->basis->transpose() *
                                  ctx->inv_root->cwiseProduct(hv));
                }
            } else if (has_batch_hvp) {
                Eigen::MatrixXd dirs_mat(dof, n_active);
                for (Eigen::Index k = 0; k < n_active; ++k) {
                    dirs_mat.col(k) = active_dirs[static_cast<std::size_t>(k)];
                }
                ctx->calls += static_cast<int>(n_active);
                const Eigen::MatrixXd hvs =
                    (*ctx->hvp_batch_oracle)(*ctx->center, dirs_mat);
                if (hvs.rows() != dof || hvs.cols() != n_active)
                    return RGSADDLE_SURFACE_FAILED;
                if (!hvs.allFinite()) return RGSADDLE_NON_FINITE;
                for (Eigen::Index k = 0; k < n_active; ++k) {
                    const int64_t r = active_rows[static_cast<std::size_t>(k)];
                    const double d_norm =
                        active_norms[static_cast<std::size_t>(k)];
                    reduced_actions[static_cast<std::size_t>(r)].head(n_vib) =
                        d_norm * (ctx->basis->transpose() *
                                  ctx->inv_root->cwiseProduct(hvs.col(k)));
                }
            } else {
                for (Eigen::Index k = 0; k < n_active; ++k) {
                    ctx->calls += 1;
                    const Eigen::VectorXd hv = (*ctx->hvp_oracle)(
                        *ctx->center, active_dirs[static_cast<std::size_t>(k)]);
                    if (hv.size() != dof) return RGSADDLE_SURFACE_FAILED;
                    if (!hv.allFinite()) return RGSADDLE_NON_FINITE;
                    const int64_t r = active_rows[static_cast<std::size_t>(k)];
                    const double d_norm =
                        active_norms[static_cast<std::size_t>(k)];
                    reduced_actions[static_cast<std::size_t>(r)].head(n_vib) =
                        d_norm * (ctx->basis->transpose() *
                                  ctx->inv_root->cwiseProduct(hv));
                }
            }
        }
        for (int64_t r = 0; r < n_dirs; ++r) {
            std::copy_n(reduced_actions[static_cast<std::size_t>(r)].data(),
                        n_pad, actions + r * n_pad);
        }
        return RGSADDLE_OK;
    } catch (...) {
        ctx->exception = std::current_exception();
        return RGSADDLE_SURFACE_FAILED;
    }
}

/// Symmetric approximate Cartesian Hessian built from certified Ritz pairs
/// `(curvatures, modes)`. Exact on the span of `modes` and strictly positive
/// (`max(max(curvatures), 1e-3)`) on the orthogonal complement.
Eigen::MatrixXd lanczosApproxHessian(Eigen::Index dof,
                                     const Eigen::VectorXd& curvatures,
                                     const Eigen::MatrixXd& modes)
{
    double floor_curv = 1.0;
    if (curvatures.size() > 0 && curvatures.allFinite())
        floor_curv = std::max(curvatures.maxCoeff(), 1.0e-3);
    Eigen::MatrixXd H = floor_curv * Eigen::MatrixXd::Identity(dof, dof);
    const Eigen::Index count =
        std::min<Eigen::Index>(curvatures.size(), modes.cols());
    if (modes.rows() == dof && count > 0) {
        for (Eigen::Index i = 0; i < count; ++i) {
            const double lam = curvatures(i);
            const Eigen::VectorXd u = modes.col(i);
            if (std::isfinite(lam) && u.allFinite())
                H += (lam - floor_curv) * (u * u.transpose());
        }
    }
    return H;
}

}  // namespace

namespace detail {

LanczosIndexResult measureLanczosIndex(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& masses,
    double step, double move,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& force,
    const Eigen::VectorXd* center_gradient, const Eigen::VectorXi* frozen,
    const Eigen::VectorXd* mode_hint, gpr::GaussianProcessRegression* hvp_gp,
    bool periodic, bool anchored, const NEBHvpOracle* hvp_oracle,
    const LanczosForceBatchFn* force_batch,
    const NEBHvpBatchOracle* hvp_batch_oracle)
{
    LanczosIndexResult result;
    auto& out = result.measurement;
    const Eigen::Index dof = positions.size();
    if (dof <= 0 || dof % 3 != 0 || masses.size() * 3 != dof ||
        !positions.allFinite() || !masses.allFinite() ||
        (masses.array() <= 0.0).any()) {
        out.reason = "invalid geometry";
        return result;
    }
    const Eigen::Index n_atoms = dof / 3;
    if (frozen != nullptr) {
        if (frozen->size() != n_atoms) {
            out.reason = "frozen flags do not match the atoms";
            return result;
        }
        if ((frozen->array() != 0).all()) {
            out.reason = "no moving coordinates";
            return result;
        }
    }
    if (dof == 3 && !anchored && frozen == nullptr) {
        out.reason = "no vibrational coordinates";
        return result;
    }
    const bool use_oracle_hvp_batch =
        hvp_gp == nullptr && hvp_batch_oracle != nullptr &&
        static_cast<bool>(*hvp_batch_oracle);
    const bool use_oracle_hvp =
        hvp_gp == nullptr && hvp_oracle != nullptr &&
        static_cast<bool>(*hvp_oracle);
    const bool use_hvp =
        hvp_gp != nullptr || use_oracle_hvp_batch || use_oracle_hvp;
    const bool has_force = static_cast<bool>(force);
    const bool has_force_batch =
        force_batch != nullptr && static_cast<bool>(*force_batch);
    if (!use_hvp && !has_force && !has_force_batch) {
        out.reason = "no force oracle for block-Lanczos";
        return result;
    }

    const Eigen::VectorXd root = gpr::optim::cartesianMassRoots(masses);
    const Eigen::VectorXd inv_root = root.cwiseInverse();
    const Eigen::MatrixXd directions = gpr::optim::vibrationalStencilDirections(
        positions, masses, periodic, anchored, frozen);
    if (directions.rows() != dof || directions.cols() == 0 ||
        !directions.allFinite()) {
        out.reason = "no vibrational coordinates";
        return result;
    }
    Eigen::MatrixXd basis;
    if (directions.cols() == dof && directions.isIdentity(0.0)) {
        basis = Eigen::MatrixXd::Identity(dof, dof);
    } else if (gpr::optim::directionsAreCoordinateAxes(directions)) {
        basis = directions;
    } else {
        const Eigen::MatrixXd weighted = root.asDiagonal() * directions;
        if (!weighted.allFinite()) {
            out.reason = "mass-weighted vibrational basis is not finite";
            return result;
        }
        const Eigen::HouseholderQR<Eigen::MatrixXd> qr(weighted);
        basis = qr.householderQ() *
                Eigen::MatrixXd::Identity(dof, directions.cols());
        if (!basis.allFinite()) {
            out.reason = "mass-weighted vibrational basis is not finite";
            return result;
        }
    }
    const int64_t n_vib = static_cast<int64_t>(basis.cols());
    const int64_t pad_atoms = (n_vib + 2) / 3;
    const int64_t n_pad = 3 * pad_atoms;

    RgsaddleClient client;
    if (!client.loaded() || !client.hasSaddleIndexBatched()) {
        out.reason = "rgsaddle block-Lanczos index certification unavailable";
        return result;
    }
    rgsaddle_saddle_check_t check{};
    if (client.saddleCheckDefault(&check) != RGSADDLE_OK) {
        out.reason = "rgsaddle_saddle_check_default failed";
        return result;
    }
    check.block = static_cast<int32_t>(
        std::max<int64_t>(1, std::min<int64_t>(check.block, n_vib)));
    check.lowest = static_cast<int32_t>(
        std::max<int64_t>(1, std::min<int64_t>(check.lowest, n_vib)));
    check.max_actions = std::max<int32_t>(check.block, check.max_actions);
    if (step > 0.0 && std::isfinite(step)) check.dr = step;

    const double doubt = 1000.0 * std::max(check.negative_tol, check.dr);
    const double pad_curv = std::max(1.0e4, 2.0 * doubt);

    const bool valid_grad = center_gradient != nullptr &&
                            center_gradient->size() == dof &&
                            center_gradient->allFinite();
    Eigen::VectorXd center_grad_full;
    int center_calls = 0;
    if (valid_grad) {
        center_grad_full = *center_gradient;
    } else if (hvp_gp == nullptr && (has_force || has_force_batch)) {
        if (has_force) {
            center_grad_full = force(positions);
        } else {
            Eigen::MatrixXd center_pt(dof, 1);
            center_pt.col(0) = positions;
            const Eigen::MatrixXd grads = (*force_batch)(center_pt);
            if (grads.rows() == 1 && grads.cols() == dof)
                center_grad_full = grads.row(0).transpose();
        }
        center_calls = 1;
        if (center_grad_full.size() != dof || !center_grad_full.allFinite()) {
            out.force_calls = center_calls;
            out.reason = "center force evaluation failed";
            return result;
        }
    } else {
        center_grad_full = Eigen::VectorXd::Zero(dof);
    }

    const Eigen::VectorXd y0 = Eigen::VectorXd::Zero(n_pad);
    const Eigen::VectorXd g0_vib =
        basis.transpose() * inv_root.cwiseProduct(center_grad_full);
    Eigen::VectorXd g0_red = Eigen::VectorXd::Zero(n_pad);
    g0_red.head(n_vib) = g0_vib;

    Eigen::VectorXd hint_red;
    const double* hint_ptr = nullptr;
    if (mode_hint != nullptr && mode_hint->size() == dof &&
        mode_hint->allFinite() && mode_hint->norm() > 0.0) {
        const Eigen::VectorXd proj =
            basis.transpose() * root.cwiseProduct(*mode_hint);
        const double pnorm = proj.norm();
        if (pnorm > 1.0e-12 && std::isfinite(pnorm)) {
            hint_red = Eigen::VectorXd::Zero(n_pad);
            hint_red.head(n_vib) = proj / pnorm;
            hint_ptr = hint_red.data();
        }
    }

    const int64_t capacity = std::max<int64_t>(
        check.lowest + (n_pad - n_vib), std::min<int64_t>(n_pad, int64_t{32}));
    std::vector<double> curv_buf(static_cast<std::size_t>(capacity), 0.0);
    std::vector<double> modes_buf(
        static_cast<std::size_t>(capacity) * static_cast<std::size_t>(n_pad),
        0.0);

    ProjectedLanczosCtx ctx;
    ctx.center = &positions;
    ctx.inv_root = &inv_root;
    ctx.basis = &basis;
    ctx.g0_vib = &g0_vib;
    ctx.force = has_force ? &force : nullptr;
    ctx.force_batch = has_force_batch ? force_batch : nullptr;
    ctx.hvp_gp = hvp_gp;
    ctx.hvp_oracle = use_oracle_hvp ? hvp_oracle : nullptr;
    ctx.hvp_batch_oracle = use_oracle_hvp_batch ? hvp_batch_oracle : nullptr;
    ctx.n_vib = static_cast<Eigen::Index>(n_vib);
    ctx.pad_curv = pad_curv;

    rgsaddle_saddle_index_t report{};
    const int rc = client.saddleIndexWithModesBatched(
        &check, pad_atoms, y0.data(), g0_red.data(), hint_ptr, nullptr,
        use_hvp ? nullptr : &projectedLanczosSurfaceCallback,
        use_hvp ? nullptr : &ctx,
        use_hvp ? &projectedLanczosHvpBatchCallback : nullptr,
        use_hvp ? &ctx : nullptr, &report, curv_buf.data(), capacity,
        modes_buf.data(), capacity);
    if (ctx.exception) std::rethrow_exception(ctx.exception);

    out.force_calls = hvp_gp != nullptr ? 0 : (center_calls + ctx.calls);
    if (rc != RGSADDLE_OK || report.certified == 0) {
        out.reason =
            "rgsaddle_saddle_index_with_modes_batched failed with status " +
            std::to_string(rc);
        return result;
    }

    const int n_raw =
        std::min<int>(report.n_curvatures, static_cast<int>(capacity));
    if (n_raw <= 0) {
        out.reason = "block-Lanczos returned no curvatures";
        return result;
    }

    std::vector<double> kept_curv;
    std::vector<Eigen::VectorXd> kept_modes;
    kept_curv.reserve(static_cast<std::size_t>(n_raw));
    kept_modes.reserve(static_cast<std::size_t>(n_raw));
    for (int c = 0; c < n_raw; ++c) {
        const double lam = curv_buf[static_cast<std::size_t>(c)];
        if (!std::isfinite(lam)) {
            out.reason = "block-Lanczos returned non-finite curvatures";
            return result;
        }
        const Eigen::Map<const Eigen::VectorXd> w(
            modes_buf.data() +
                static_cast<std::size_t>(c) * static_cast<std::size_t>(n_pad),
            n_pad);
        if (!w.allFinite()) {
            out.reason = "block-Lanczos returned non-finite modes";
            return result;
        }
        const Eigen::VectorXd w_vib = w.head(n_vib);
        if (n_pad > n_vib && w_vib.squaredNorm() < 0.5) continue;
        Eigen::VectorXd d = inv_root.cwiseProduct(basis * w_vib);
        const double d_norm = d.norm();
        if (!(d_norm > 0.0) || !std::isfinite(d_norm)) continue;
        d /= d_norm;
        kept_curv.push_back(lam);
        kept_modes.push_back(std::move(d));
    }
    if (kept_curv.empty() && report.index == 0 && n_vib == 1) {
        Eigen::VectorXd d = inv_root.cwiseProduct(basis.col(0));
        const double d_norm = d.norm();
        if (d_norm > 0.0 && std::isfinite(d_norm)) {
            kept_curv.push_back(pad_curv);
            kept_modes.push_back(d / d_norm);
        }
    }
    const int n_curv = static_cast<int>(kept_curv.size());
    if (n_curv <= 0) {
        out.reason = "block-Lanczos returned no vibrational curvatures";
        return result;
    }
    out.curvatures.resize(n_curv);
    result.modes.resize(dof, n_curv);
    for (int c = 0; c < n_curv; ++c) {
        out.curvatures(c) = kept_curv[static_cast<std::size_t>(c)];
        result.modes.col(c) = kept_modes[static_cast<std::size_t>(c)];
    }

    out.measured = true;
    out.negative = report.index;
    out.unresolved = report.converged != 0 ? 0 : 1;
    out.positive = std::max(0, n_curv - out.negative - out.unresolved);
    out.pass = report.converged != 0 && report.index == 1;
    out.resolution = check.negative_tol;
    if (out.pass) return result;

    int soft = 0;
    if (out.negative > 1) {
        // Keep the most negative mode (index 0) and escape along the softest
        // extra negative mode.
        soft = std::min(out.negative - 1, n_curv - 1);
    } else if (out.unresolved > 0) {
        soft = (out.negative == 1 && n_curv > 1) ? 1 : 0;
    } else {
        for (int i = 0; i < n_curv; ++i) {
            if (out.curvatures(i) > check.negative_tol) {
                soft = i;
                break;
            }
        }
    }
    out.soft_mode = soft;
    Eigen::VectorXd direction = result.modes.col(soft);
    const double norm = direction.norm();
    if (!(norm > 0.0) || !std::isfinite(norm) || !direction.allFinite()) {
        out.reason = "block-Lanczos soft mode has no Cartesian direction";
        return result;
    }
    direction /= norm;
    if (center_grad_full.dot(direction) > 0.0) direction = -direction;
    if (!(move > 0.0) || !std::isfinite(move)) {
        out.reason = "no step length";
        return result;
    }
    out.step = move * direction;
    return result;
}

}  // namespace detail

Eigen::MatrixXd oracleStencilDirections(const Eigen::VectorXd& positions,
                                        const gpr::AtomsConfiguration* atoms,
                                        gpr::optim::VibrationalStencil stencil)
{
    const Frame frame = frameFor(positions, atoms);
    if (!frame.usable)
        throw std::invalid_argument("invalid geometry for an oracle stencil");
    return stencilDirections(frame, positions, stencil);
}

VibrationalIndexDecision decideVibrationalIndex(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& gradient,
    const gpr::AtomsConfiguration* atoms, gpr::GaussianProcessRegression* gp,
    double variance, double variance_threshold, double move,
    double stencil_step, const NEBOracle* oracle, const NEBBatchOracle* batch,
    Eigen::Index batch_chunk, gpr::optim::VibrationalStencil stencil,
    const NEBHvpOracle* hvp_oracle, const NEBHvpBatchOracle* hvp_batch_oracle)
{
    VibrationalIndexDecision decision;
    const Frame frame = frameFor(positions, atoms);
    if (!frame.usable) return decision;
    const Eigen::VectorXd* gradient_ptr =
        gradient.size() == positions.size() && gradient.allFinite() ? &gradient
                                                                    : nullptr;
    auto classify = [&](const Eigen::MatrixXd& columns, const char* source,
                        int true_calls,
                        const Eigen::MatrixXd* measured = nullptr) {
        return fromMeasurement(
            indexFromCartesianColumns(columns, positions, frame.masses, move,
                                      gradient_ptr, frame.frozen_ptr,
                                      frame.anchored, measured),
            source, true_calls, variance, variance_threshold);
    };

    // The mean Hessian screens the point. Posterior energy variance above
    // the caller's threshold, or three or more negative surrogate modes,
    // is the only reason to buy a true stencil. A resolved index-1
    // surrogate accepts. Two surrogate negatives, or none, are the hollow
    // adatom's false reading of a true index-1 saddle: they neither spend
    // true calls nor withdraw the converged claim.
    //
    // The band row is every atom in file order. The kernel reads that row
    // as atoms_mov. A session that never loaded a geometry (standard and
    // AIE leave the GP uninitialised) has an empty moving set, and a
    // derivative channel then indexes past it. Skip the surrogate and
    // screen on the true surface instead of throwing.
    VibrationalIndexDecision surrogate_decision;
    Eigen::VectorXd surrogate_mode_hint;
    bool have_surrogate = false;
    bool uncertain = true;
    const bool surrogate_geometry =
        gp != nullptr && atoms != nullptr && atoms->atoms_mov.type.size() > 0 &&
        3 * atoms->atoms_mov.type.size() == positions.size();
    if (surrogate_geometry) {
        if (!std::isfinite(variance)) variance = energyVariance(*gp, positions);
        uncertain = !std::isfinite(variance) || variance > variance_threshold;
        if (stencil == gpr::optim::VibrationalStencil::Lanczos) {
            const auto hvp_result = detail::measureLanczosIndex(
                positions, frame.masses,
                stencil_step > 0.0 && std::isfinite(stencil_step) ? stencil_step
                                                                  : 1.0e-3,
                move, {}, gradient_ptr, frame.frozen_ptr, nullptr, gp,
                frame.periodic, frame.anchored);
            if (hvp_result.measurement.measured) {
                surrogate_decision =
                    fromMeasurement(hvp_result.measurement, "surrogate", 0,
                                    variance, variance_threshold);
                have_surrogate = true;
                if (hvp_result.modes.cols() > 0 &&
                    hvp_result.modes.rows() == positions.size() &&
                    hvp_result.modes.col(0).allFinite())
                    surrogate_mode_hint = hvp_result.modes.col(0);
            }
        }
        if (!have_surrogate) {
            const Eigen::MatrixXd hessian = surrogateHessian(*gp, positions);
            if (hessian.rows() == positions.size() && hessian.allFinite()) {
                surrogate_decision = classify(hessian, "surrogate", 0);
                have_surrogate = true;
            }
        }
        if (have_surrogate) {
            const auto& surrogate = surrogate_decision;
            std::cout << "[neb] vibrational index: source=surrogate"
                      << " negative=" << surrogate.negative
                      << " unresolved=" << surrogate.unresolved
                      << " resolution=" << surrogate.resolution
                      << " variance=" << variance
                      << " threshold=" << variance_threshold << " true_calls=0"
                      << " pass=" << (surrogate.accept ? "yes" : "no") << "\n";
            if (surrogate.checked && !uncertain && surrogate.unresolved == 0 &&
                surrogate.negative <= 2) {
                // A resolved index-1 surrogate is the decision. Zero, one,
                // or two negatives under the variance threshold are not a
                // refutation: the hollow adatom's mean Hessian reports two
                // or none at a true index-1 saddle. Leave the converged
                // claim in place and spend no true calls. An empty or
                // non-finite spectrum is the same non-refutation: it is
                // not a count of negative modes.
                surrogate_decision.checked = true;
                surrogate_decision.accept = true;
                return surrogate_decision;
            }
        }
    }

    if (oracle == nullptr || !(stencil_step > 0.0) ||
        !std::isfinite(stencil_step)) {
        // A resolved low-variance surrogate with three or more negative
        // modes is a refusal even when the true stencil cannot be bought.
        if (have_surrogate && !uncertain && surrogate_decision.checked &&
            surrogate_decision.curvatures.size() > 0 &&
            surrogate_decision.curvatures.allFinite() &&
            surrogate_decision.unresolved == 0 &&
            surrogate_decision.negative > 2)
            return surrogate_decision;
        decision.checked = false;
        return decision;
    }
    if (stencil == gpr::optim::VibrationalStencil::Lanczos) {
        const Eigen::VectorXd x = detail::broadcastRootVector(positions);
        const auto force_fn = [&](const Eigen::VectorXd& point) {
            const Eigen::VectorXd p = detail::broadcastRootVector(point);
            const auto observed = detail::evaluateOwnedOraclePositions(
                p, *oracle, batch, batch_chunk);
            if (!observed.complete(1)) return Eigen::VectorXd{};
            return Eigen::VectorXd(observed.gradient.row(0).transpose());
        };
        const detail::LanczosForceBatchFn force_batch_fn =
            [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
            const Eigen::MatrixXd P = detail::broadcastRootArray(points);
            const auto observed = detail::evaluateOwnedOraclePositions(
                P, *oracle, batch, batch_chunk);
            if (!observed.complete(P.cols())) return {};
            return observed.gradient;
        };
        const Eigen::VectorXd* hint_ptr =
            surrogate_mode_hint.size() == x.size() &&
                    surrogate_mode_hint.allFinite()
                ? &surrogate_mode_hint
                : nullptr;
        NEBHvpOracle root_hvp;
        if (hvp_oracle != nullptr && *hvp_oracle) {
            root_hvp = [hvp_oracle](const Eigen::VectorXd& pos,
                                    const Eigen::VectorXd& dir) {
                return evaluateRootHvp(pos, dir, *hvp_oracle);
            };
        }
        NEBHvpBatchOracle root_hvp_batch;
        if (hvp_batch_oracle != nullptr && *hvp_batch_oracle) {
            root_hvp_batch = [hvp_batch_oracle](const Eigen::VectorXd& pos,
                                                const Eigen::MatrixXd& dirs) {
                return evaluateRootHvpBatch(pos, dirs, *hvp_batch_oracle);
            };
        }
        const auto lanczos = detail::measureLanczosIndex(
            x, frame.masses, stencil_step, move, force_fn, gradient_ptr,
            frame.frozen_ptr, hint_ptr, nullptr, frame.periodic, frame.anchored,
            root_hvp ? &root_hvp : nullptr, &force_batch_fn,
            root_hvp_batch ? &root_hvp_batch : nullptr);
        const auto& measured = lanczos.measurement;
        if (!measured.measured) return decision;
        auto truth = fromMeasurement(measured, "true", measured.force_calls,
                                     variance, variance_threshold);
        std::cout << "[neb] vibrational index: source=true"
                  << " negative=" << truth.negative
                  << " unresolved=" << truth.unresolved
                  << " resolution=" << truth.resolution
                  << " true_calls=" << truth.true_calls
                  << " pass=" << (truth.accept ? "yes" : "no")
                  << " eigenvalues=[";
        for (Eigen::Index i = 0; i < measured.curvatures.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << measured.curvatures(i);
        }
        std::cout << "]\n";
        return truth;
    }
    // A free molecule whose coordinates are pure rigid motion has no
    // vibrational index. Leave the caller's convergence claim unchanged
    // and spend no true evaluations. Full still measures every coordinate.
    // A periodic cell keeps rotations, so an empty free complement is not
    // an empty stencil.
    if (stencil == gpr::optim::VibrationalStencil::Vibrational &&
        !frame.periodic && !frame.anchored && frame.frozen_ptr == nullptr &&
        gpr::optim::vibrationalComplement(positions, frame.masses).cols() ==
            0) {
        decision.checked = false;
        return decision;
    }
    const Eigen::MatrixXd directions =
        stencilDirections(frame, positions, stencil);
    if (directions.cols() == 0) {
        decision.checked = false;
        return decision;
    }
    CartesianOracleStencil oracle_stencil;
    if (gradient_ptr != nullptr) {
        const CartesianOracleCenter center{positions, 0.0, gradient};
        oracle_stencil =
            evaluateCartesianOracleStencil(positions, stencil_step, directions,
                                           *oracle, center, batch, batch_chunk);
    } else {
        oracle_stencil = evaluateCartesianOracleStencil(
            positions, stencil_step, directions, *oracle, batch, batch_chunk);
    }
    int true_calls = 0;
    if (!oracle_stencil.complete()) return decision;
    // The center column is reused when a gradient was supplied. Every
    // other column is one displaced force evaluation.
    true_calls = static_cast<int>(oracle_stencil.positions.cols() -
                                  (gradient_ptr ? 1 : 0));
    const Eigen::MatrixXd columns = stencilHessianColumns(oracle_stencil);
    if (columns.rows() != positions.size()) return decision;
    const auto measured = indexFromCartesianColumns(
        columns, positions, frame.masses, move, gradient_ptr, frame.frozen_ptr,
        frame.anchored, &oracle_stencil.directions);
    auto truth = fromMeasurement(measured, "true", true_calls, variance,
                                 variance_threshold);
    std::cout << "[neb] vibrational index: source=true"
              << " negative=" << truth.negative
              << " unresolved=" << truth.unresolved
              << " resolution=" << truth.resolution
              << " true_calls=" << truth.true_calls
              << " pass=" << (truth.accept ? "yes" : "no") << " eigenvalues=[";
    for (Eigen::Index i = 0; i < measured.curvatures.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << measured.curvatures(i);
    }
    std::cout << "]\n";
    return truth;
}

void applyVibrationalIndexDecision(GPNEBResult& result,
                                   const VibrationalIndexDecision& decision,
                                   int outer_budget)
{
    if (!result.converged || !result.path) return;
    result.index_checked = decision.checked;
    result.index_negative = decision.negative;
    result.index_unresolved = decision.unresolved;
    result.index_resolution = decision.resolution;
    result.index_gate_true_calls += decision.true_calls;
    result.oracle_calls += decision.true_calls;
    result.oracle_calls_outer += decision.true_calls;
    result.index_continue = false;
    if (!decision.checked) return;
    if (decision.accept) return;
    const int image = result.max_energy_image;
    auto& path = *result.path;
    const bool interior = image > 0 && image < path.numImages() - 1;
    const bool budget_left =
        result.outer_iterations < outer_budget && interior &&
        decision.step.size() == path.image(image).positions.size() &&
        decision.step.allFinite();
    result.withdrawConvergence();
    if (!budget_left) {
        result.index_refused = true;
        std::cout << "[neb] vibrational index: action=refuse"
                  << " negative=" << decision.negative
                  << " unresolved=" << decision.unresolved
                  << " outer=" << result.outer_iterations
                  << " budget=" << outer_budget << "\n";
        return;
    }
    path.image(image).positions += decision.step;
    path.image(image).evaluated = false;
    result.index_continue = true;
    std::cout << "[neb] vibrational index: action=continue"
              << " negative=" << decision.negative
              << " unresolved=" << decision.unresolved
              << " step=" << decision.step.norm()
              << " outer=" << result.outer_iterations
              << " budget=" << outer_budget << "\n";
}

namespace {

struct StencilRecord {
    gpr::optim::ForceStopMeasurement measurement;
    VibrationalIndexMeasurement index;
    CartesianOracleStencil stencil;
    Eigen::MatrixXd lanczos_modes;
};

std::string geometryKey(const Eigen::VectorXd& center,
                        gpr::optim::VibrationalStencil mode, double step,
                        const Frame& frame)
{
    std::ostringstream out;
    out.setf(std::ios::scientific);
    out.precision(17);
    for (Eigen::Index i = 0; i < center.size(); ++i) {
        if (i) out << ',';
        out << center(i);
    }
    out << (mode == gpr::optim::VibrationalStencil::Vibrational
                ? "|v"
                : (mode == gpr::optim::VibrationalStencil::Lanczos ? "|l"
                                                                   : "|f"));
    out << "|s" << step;
    out << "|p" << (frame.periodic ? 1 : 0);
    out << "|a" << (frame.anchored ? 1 : 0);
    out << "|m";
    for (Eigen::Index i = 0; i < frame.masses.size(); ++i) {
        if (i) out << ',';
        out << frame.masses(i);
    }
    if (frame.frozen.size() > 0) {
        out << "|z";
        for (Eigen::Index i = 0; i < frame.frozen.size(); ++i)
            out << (frame.frozen(i) == 0 ? '0' : '1');
    }
    return out.str();
}

}  // namespace

struct ForceStopStencilCache {
    std::map<std::string, StencilRecord> records;
};

void resetForceStopStencilCache() { }

void shareForceStopStencilCache(ActiveLearningSession* session,
                                GPNEBResult& result)
{
    if (session == nullptr) return;
    if (!session->force_stop_stencil_cache)
        session->force_stop_stencil_cache =
            std::make_shared<ForceStopStencilCache>();
    result.force_stop_stencil_cache = session->force_stop_stencil_cache;
}

void writeForceStopHandoff(const std::string& archive_dir,
                           const GPNEBResult& result)
{
    if (archive_dir.empty() || !result.force_stop_hand_off) return;
    std::ofstream out(archive_dir + "/force-stop-handoff.bin",
                      std::ios::binary);
    if (!out) return;
    // 0x46534832 carries the deferred flag and the lowest modes.
    // 0x46534831 was positions and gradients only.
    const int magic = 0x46534832;
    const int dof = static_cast<int>(result.force_stop_positions.rows());
    const int npts = static_cast<int>(result.force_stop_positions.cols());
    const int nmodes =
        result.force_stop_modes.rows() == result.force_stop_positions.rows()
            ? static_cast<int>(result.force_stop_modes.cols())
            : 0;
    int flags = 0;
    if (!result.force_stop_deferred && !result.force_stop_inconclusive &&
        !result.force_stop_certified)
        flags |= 1;
    if (result.force_stop_inconclusive) flags |= 2;
    if (result.force_stop_deferred) flags |= 4;
    out.write(reinterpret_cast<const char*>(&magic), sizeof magic);
    out.write(reinterpret_cast<const char*>(&dof), sizeof dof);
    out.write(reinterpret_cast<const char*>(&npts), sizeof npts);
    out.write(reinterpret_cast<const char*>(&nmodes), sizeof nmodes);
    out.write(reinterpret_cast<const char*>(&result.force_stop_displacement),
              sizeof result.force_stop_displacement);
    out.write(reinterpret_cast<const char*>(&flags), sizeof flags);
    if (npts > 0 && dof > 0) {
        out.write(
            reinterpret_cast<const char*>(result.force_stop_positions.data()),
            sizeof(double) * result.force_stop_positions.size());
        out.write(
            reinterpret_cast<const char*>(result.force_stop_gradients.data()),
            sizeof(double) * result.force_stop_gradients.size());
    }
    const int nenergy = static_cast<int>(result.force_stop_energies.size());
    out.write(reinterpret_cast<const char*>(&nenergy), sizeof nenergy);
    if (nenergy > 0)
        out.write(
            reinterpret_cast<const char*>(result.force_stop_energies.data()),
            sizeof(double) * nenergy);
    if (nmodes > 0)
        out.write(reinterpret_cast<const char*>(result.force_stop_modes.data()),
                  sizeof(double) * static_cast<std::size_t>(dof * nmodes));
}

std::optional<ForceStopHandoffStencil> readForceStopHandoff(
    const std::string& archive_dir, const Eigen::VectorXd& center)
{
    if (archive_dir.empty() || center.size() == 0) return std::nullopt;
    std::ifstream in(archive_dir + "/force-stop-handoff.bin", std::ios::binary);
    if (!in) return std::nullopt;
    int magic = 0, dof = 0, npts = 0, flags = 0, nenergy = 0, nmodes = 0;
    double step = 0.0;
    in.read(reinterpret_cast<char*>(&magic), sizeof magic);
    in.read(reinterpret_cast<char*>(&dof), sizeof dof);
    in.read(reinterpret_cast<char*>(&npts), sizeof npts);
    const bool version2 = magic == 0x46534832;
    if (version2) in.read(reinterpret_cast<char*>(&nmodes), sizeof nmodes);
    in.read(reinterpret_cast<char*>(&step), sizeof step);
    in.read(reinterpret_cast<char*>(&flags), sizeof flags);
    if (!in || (magic != 0x46534831 && magic != 0x46534832) || dof < 0 ||
        npts < 0 || nmodes < 0)
        return std::nullopt;
    ForceStopHandoffStencil stencil;
    stencil.step = step;
    stencil.higher_order = (flags & 1) != 0;
    stencil.inconclusive = (flags & 2) != 0;
    stencil.deferred = version2 && (flags & 4) != 0;
    if (stencil.deferred && npts == 0) return stencil;
    if (dof != center.size() || npts <= 0 || dof <= 0) return std::nullopt;
    stencil.positions.resize(dof, npts);
    stencil.gradients.resize(npts, dof);
    in.read(reinterpret_cast<char*>(stencil.positions.data()),
            sizeof(double) * stencil.positions.size());
    in.read(reinterpret_cast<char*>(stencil.gradients.data()),
            sizeof(double) * stencil.gradients.size());
    in.read(reinterpret_cast<char*>(&nenergy), sizeof nenergy);
    if (nenergy > 0) {
        stencil.energies.resize(static_cast<std::size_t>(nenergy));
        in.read(reinterpret_cast<char*>(stencil.energies.data()),
                sizeof(double) * static_cast<std::size_t>(nenergy));
    }
    if (version2 && nmodes > 0) {
        stencil.lowest_modes.resize(dof, nmodes);
        in.read(reinterpret_cast<char*>(stencil.lowest_modes.data()),
                sizeof(double) * stencil.lowest_modes.size());
    }
    if (!in || stencil.positions.cols() < 1) return std::nullopt;
    stencil.center = stencil.positions.col(0);
    Eigen::MatrixXd held_center(stencil.center.size(), 1);
    held_center.col(0) = stencil.center;
    if (gpr::optim::forceStopHeldColumn(held_center, center) < 0)
        return std::nullopt;
    return stencil;
}

int appendForceStopObservations(gpr::Observation& observations,
                                const ForceStopHandoffStencil& handoff)
{
    if (handoff.positions.cols() == 0 || handoff.gradients.rows() == 0)
        return 0;
    const Eigen::Index dof = handoff.positions.rows();
    if (handoff.gradients.cols() != dof) return 0;
    if (observations.R.cols() != 0 && observations.R.cols() != dof) return 0;
    int added = 0;
    for (Eigen::Index col = 0; col < handoff.positions.cols(); ++col) {
        if (col >= handoff.gradients.rows()) break;
        const Eigen::VectorXd position = handoff.positions.col(col);
        const Eigen::VectorXd gradient = handoff.gradients.row(col).transpose();
        if (!position.allFinite() || !gradient.allFinite()) continue;
        if (gpr::optim::forceStopHeldColumn(observations.R.transpose(),
                                            position) >= 0)
            continue;
        const Eigen::Index row = observations.R.rows();
        observations.R.conservativeResize(row + 1, dof);
        observations.E.conservativeResize(row + 1, 1);
        observations.G.conservativeResize(row + 1, dof);
        observations.R.row(row) = position.transpose();
        observations.E(row, 0) =
            col < static_cast<Eigen::Index>(handoff.energies.size())
                ? handoff.energies[static_cast<std::size_t>(col)]
                : 0.0;
        observations.G.row(row) = gradient.transpose();
        ++added;
    }
    return added;
}

bool seedDimerModeFromForceStop(gpr::Coord& orient,
                                const ForceStopHandoffStencil& handoff)
{
    if (orient.rows() != 1 || handoff.lowest_modes.cols() < 1 ||
        handoff.lowest_modes.rows() != orient.cols())
        return false;
    Eigen::VectorXd mode = handoff.lowest_modes.col(0);
    if (!mode.allFinite() || !(mode.norm() > 0.0)) return false;
    mode.normalize();
    orient.row(0) = mode.transpose();
    return true;
}

void certifyForceStoppedNeb(GPNEBResult& result, NEBOracle& oracle,
                            const GPNEBConfig& config,
                            const gpr::AtomsConfiguration* atoms,
                            gpr::GaussianProcessRegression* gp)
{
    if (!config.force_stop_certificate) return;
    if (!result.converged || !result.path) return;
    const int image = result.max_energy_image;
    NEBPath& path = *result.path;
    if (image <= 0 || image >= path.numImages() - 1) return;
    auto& climbing = path.image(image);
    if (!climbing.evaluated || !std::isfinite(path.saddleForce(image)) ||
        !(path.saddleForce(image) < config.conv_tol))
        return;
    const double step =
        gpr::optim::stencilStepOrDefault(config.ci_stencil_step);
    const gpr::optim::VibrationalStencil stencil_mode =
        config.vibrational_stencil;
    const Frame frame = frameFor(climbing.positions, atoms);
    if (!frame.usable) return;
    if (!result.force_stop_stencil_cache)
        result.force_stop_stencil_cache =
            std::make_shared<ForceStopStencilCache>();
    auto& stencil_cache = result.force_stop_stencil_cache->records;
    gpr::optim::ForceStopStencilQuery query;
    query.family = gpr::optim::SaddleSearchFamily::Neb;
    query.requested = config.force_stop_certificate;
    query.following_stage_owns_certificate = config.saddle_stage_follows;
    query.columns_already_measured = false;
    {
        const auto held = stencil_cache.find(
            geometryKey(climbing.positions, stencil_mode, step, frame));
        query.columns_already_measured =
            held != stencil_cache.end() && held->second.index.measured &&
            held->second.index.curvatures.allFinite();
    }
    const gpr::optim::ForceStopStencilPlan plan =
        gpr::optim::planForceStopStencil(query);
    if (plan.defer_certificate) {
        const auto outcome = gpr::optim::runForceStopCertificate(
            [] { return gpr::optim::ForceStopMeasurement{}; },
            [] { return -1; }, plan);
        result.force_stop_certificate_calls = outcome.calls;
        result.force_stop_certified = false;
        result.force_stop_hand_off = outcome.hand_off;
        result.force_stop_deferred = outcome.deferred_to_following_stage;
        result.index_checked = false;
        result.index_continue = false;
        result.index_refused = false;
        std::cout << "[neb] force-stop stencil: deferred to the saddle stage\n";
        return;
    }
    VibrationalIndexMeasurement latest;
    CartesianOracleStencil stencil;
    Eigen::MatrixXd lanczos_modes;
    const Eigen::VectorXd stopped_at = climbing.positions;
    // A resumed band arrives with the calls of its earlier certificates.
    const int earlier_calls = result.force_stop_certificate_calls;
    const auto measure_once = [&]() {
        gpr::optim::ForceStopMeasurement measured;
        const Eigen::VectorXd center = climbing.positions;
        const std::string key = geometryKey(center, stencil_mode, step, frame);
        const auto cached = stencil_cache.find(key);
        if (cached != stencil_cache.end() && cached->second.index.measured &&
            cached->second.index.curvatures.allFinite()) {
            latest = cached->second.index;
            stencil = cached->second.stencil;
            lanczos_modes = cached->second.lanczos_modes;
            measured = cached->second.measurement;
            measured.calls = 0;
            std::cout << "[neb] force-stop stencil: cached geometry"
                      << " negative=" << latest.negative
                      << " first_order=" << measured.first_order
                      << " higher_order=" << measured.higher_order << "\n";
            return measured;
        }
        if (cached != stencil_cache.end()) stencil_cache.erase(key);
        // A failed rebuild must not republish the previous geometry.
        latest = VibrationalIndexMeasurement{};
        lanczos_modes.resize(0, 0);
        const bool reuse = climbing.gradient.size() == center.size() &&
                           climbing.gradient.allFinite() &&
                           std::isfinite(climbing.energy);
        if (stencil_mode == gpr::optim::VibrationalStencil::Lanczos) {
            const auto t0 = std::chrono::steady_clock::now();
            const Eigen::VectorXd x = detail::broadcastRootVector(center);
            std::vector<Eigen::VectorXd> rec_pos;
            std::vector<Eigen::VectorXd> rec_grad;
            std::vector<double> rec_energy;
            if (reuse) {
                rec_pos.push_back(x);
                rec_grad.push_back(climbing.gradient);
                rec_energy.push_back(climbing.energy);
            }
            const auto force_fn = [&](const Eigen::VectorXd& point) {
                const Eigen::VectorXd p = detail::broadcastRootVector(point);
                const auto observed = detail::evaluateOwnedOraclePositions(
                    p, oracle, &config.batch_oracle, config.oracle_batch_chunk);
                if (!observed.complete(1)) return Eigen::VectorXd{};
                Eigen::VectorXd g = observed.gradient.row(0).transpose();
                rec_pos.push_back(p);
                rec_grad.push_back(g);
                rec_energy.push_back(observed.energy.front());
                return g;
            };
            const detail::LanczosForceBatchFn force_batch_fn =
                [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
                const Eigen::MatrixXd P = detail::broadcastRootArray(points);
                const auto observed = detail::evaluateOwnedOraclePositions(
                    P, oracle, &config.batch_oracle, config.oracle_batch_chunk);
                if (!observed.complete(P.cols())) return {};
                for (Eigen::Index k = 0; k < P.cols(); ++k) {
                    rec_pos.push_back(P.col(k));
                    rec_grad.push_back(observed.gradient.row(k).transpose());
                    rec_energy.push_back(
                        observed.energy[static_cast<std::size_t>(k)]);
                }
                return observed.gradient;
            };
            const Eigen::VectorXd* gradient =
                reuse ? &climbing.gradient : nullptr;
            Eigen::VectorXd mode_hint;
            const Eigen::VectorXd tangent = path.tangentAt(image);
            if (tangent.size() == x.size() && tangent.allFinite() &&
                tangent.norm() > 0.0) {
                mode_hint = tangent.normalized();
            }
            const bool surrogate_geometry =
                gp != nullptr && atoms != nullptr &&
                atoms->atoms_mov.type.size() > 0 &&
                3 * atoms->atoms_mov.type.size() == x.size();
            if (surrogate_geometry) {
                const Eigen::VectorXd* seed =
                    mode_hint.size() == x.size() ? &mode_hint : nullptr;
                const auto surrogate = detail::measureLanczosIndex(
                    x, frame.masses, step, step, {}, gradient, frame.frozen_ptr,
                    seed, gp, frame.periodic, frame.anchored);
                if (surrogate.measurement.measured &&
                    surrogate.measurement.negative >= 1 &&
                    surrogate.modes.rows() == x.size() &&
                    surrogate.modes.cols() > 0 &&
                    surrogate.modes.col(0).allFinite() &&
                    surrogate.modes.col(0).norm() > 0.0) {
                    mode_hint = surrogate.modes.col(0).normalized();
                }
            }
            if (mode_hint.size() == x.size()) {
                mode_hint = detail::broadcastRootVector(mode_hint);
            }
            const Eigen::VectorXd* hint_ptr =
                mode_hint.size() == x.size() && mode_hint.allFinite() &&
                        mode_hint.norm() > 0.0
                    ? &mode_hint
                    : nullptr;
            NEBHvpOracle root_hvp;
            NEBHvpBatchOracle root_hvp_batch;
            if (config.hvp_oracle || config.hvp_batch_oracle) {
                bool hvp_ready = true;
                if (config.has_hvp_oracle) {
                    int rank = 0;
#ifdef GPR_HAVE_MPI
                    int mpi_up = 0;
                    MPI_Initialized(&mpi_up);
                    if (mpi_up) {
                        int mpi_down = 0;
                        MPI_Finalized(&mpi_down);
                        if (!mpi_down) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
                    }
#endif
                    Eigen::VectorXd flag(1);
                    flag(0) =
                        (rank == 0 && config.has_hvp_oracle()) ? 1.0 : 0.0;
                    hvp_ready = detail::broadcastRootVector(flag)(0) == 1.0;
                }
                if (hvp_ready) {
                    if (config.hvp_oracle) {
                        root_hvp = [&config](const Eigen::VectorXd& pos,
                                             const Eigen::VectorXd& dir) {
                            return evaluateRootHvp(pos, dir, config.hvp_oracle);
                        };
                    }
                    if (config.hvp_batch_oracle) {
                        root_hvp_batch = [&config](
                                             const Eigen::VectorXd& pos,
                                             const Eigen::MatrixXd& dirs) {
                            return evaluateRootHvpBatch(
                                pos, dirs, config.hvp_batch_oracle);
                        };
                    }
                }
            }
            const auto lanczos = detail::measureLanczosIndex(
                x, frame.masses, step, step, force_fn, gradient,
                frame.frozen_ptr, hint_ptr, nullptr, frame.periodic,
                frame.anchored, root_hvp ? &root_hvp : nullptr, &force_batch_fn,
                root_hvp_batch ? &root_hvp_batch : nullptr);
            latest = lanczos.measurement;
            lanczos_modes = lanczos.modes;
            stencil = CartesianOracleStencil{};
            stencil.displacement = step;
            stencil.center_reused = reuse;
            stencil.wall_seconds =
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0)
                    .count();
            const Eigen::Index npts = static_cast<Eigen::Index>(rec_pos.size());
            if (npts > 0) {
                stencil.positions.resize(x.size(), npts);
                stencil.observations.gradient.resize(npts, x.size());
                stencil.observations.energy = rec_energy;
                stencil.observations.valid.assign(
                    static_cast<std::size_t>(npts), 1);
                for (Eigen::Index k = 0; k < npts; ++k) {
                    stencil.positions.col(k) =
                        rec_pos[static_cast<std::size_t>(k)];
                    stencil.observations.gradient.row(k) =
                        rec_grad[static_cast<std::size_t>(k)].transpose();
                }
            }
            measured.calls = latest.force_calls;
            measured.measured = latest.measured;
            measured.first_order = latest.pass;
            measured.higher_order = latest.negative > 1;
            if (lanczos_modes.rows() == x.size() && lanczos_modes.cols() > 0) {
                measured.lowest_modes = lanczos_modes.leftCols(
                    std::min<Eigen::Index>(lanczos_modes.cols(), 4));
            }
            measured.positions = stencil.positions;
            measured.gradients = stencil.observations.gradient;
            measured.center = x;
            measured.step = step;
        } else {
            const Eigen::MatrixXd directions =
                stencilDirections(frame, center, stencil_mode);
            if (reuse) {
                const CartesianOracleCenter held{center, climbing.energy,
                                                 climbing.gradient};
                stencil = evaluateCartesianOracleStencil(
                    center, step, directions, oracle, held,
                    &config.batch_oracle, config.oracle_batch_chunk);
            } else {
                stencil = evaluateCartesianOracleStencil(
                    center, step, directions, oracle, &config.batch_oracle,
                    config.oracle_batch_chunk);
            }
            // The provider attempts all requested rows, including invalid ones.
            measured.calls = static_cast<int>(stencil.positions.cols()) -
                             static_cast<int>(stencil.center_reused);
            const Eigen::MatrixXd columns = stencilHessianColumns(stencil);
            if (columns.rows() == center.size() && frame.usable) {
                const Eigen::VectorXd* gradient =
                    reuse ? &climbing.gradient : nullptr;
                latest = indexFromCartesianColumns(
                    columns, center, frame.masses, step, gradient,
                    frame.frozen_ptr, frame.anchored, &stencil.directions);
                measured.measured = latest.measured;
                measured.first_order = latest.pass;
                measured.higher_order = latest.negative > 1;
            }
        }
        std::cout << "[neb] force-stop stencil: negative=" << latest.negative
                  << " unresolved=" << latest.unresolved
                  << " calls=" << measured.calls
                  << " first_order=" << measured.first_order
                  << " higher_order=" << measured.higher_order << "\n";
        if (latest.measured && latest.curvatures.allFinite())
            stencil_cache[key] =
                StencilRecord{measured, latest, stencil, lanczos_modes};
        return measured;
    };
    const auto measure_trial = [&](const Eigen::VectorXd& trial) {
        const Eigen::VectorXd position = detail::broadcastRootVector(trial);
        const auto observed = detail::evaluateOwnedOraclePositions(
            position, oracle, &config.batch_oracle, config.oracle_batch_chunk);
        if (!observed.complete(1)) return false;
        // Keep the last measured geometry intact on a rejected step.
        climbing.positions = position;
        climbing.energy = observed.energy.front();
        climbing.gradient = observed.gradient.row(0).transpose();
        climbing.evaluated = true;
        return true;
    };
    // A following saddle owns an inconclusive or higher-order stencil.
    // The columns were already paid for: hand them over and do not
    // measure again. The final stage still refines, then certifies.
    gpr::optim::ForceStopCertificateResult outcome;
    if (config.saddle_stage_follows) {
        const auto cached = stencil_cache.find(
            geometryKey(climbing.positions, stencil_mode, step, frame));
        gpr::optim::ForceStopMeasurement prior;
        if (cached != stencil_cache.end()) {
            prior = cached->second.measurement;
            prior.calls = 0;
            stencil = cached->second.stencil;
            latest = cached->second.index;
            lanczos_modes = cached->second.lanczos_modes;
            if (stencil_mode == gpr::optim::VibrationalStencil::Lanczos) {
                if (lanczos_modes.rows() == climbing.positions.size() &&
                    lanczos_modes.cols() > 0) {
                    prior.lowest_modes = lanczos_modes.leftCols(
                        std::min<Eigen::Index>(lanczos_modes.cols(), 4));
                }
                prior.positions = stencil.positions;
                prior.gradients = stencil.observations.gradient;
                prior.center = climbing.positions;
                prior.step = step;
            } else {
                const Eigen::MatrixXd columns = stencilHessianColumns(stencil);
                if (columns.rows() == climbing.positions.size() &&
                    frame.masses.size() * 3 == climbing.positions.size()) {
                    prior.hessian = columns;
                    prior.lowest_modes = gpr::optim::forceStopLowestModes(
                        stencilIndex(frame, columns, climbing.positions,
                                     stencil.directions),
                        frame.masses, 4);
                    prior.positions = stencil.positions;
                    prior.gradients = stencil.observations.gradient;
                    prior.center = climbing.positions;
                    prior.step = step;
                }
            }
        }
        outcome = gpr::optim::runForceStopCertificate(
            measure_once, [] { return -1; }, plan, &prior);
    } else {
        int rejected = 0;
        outcome = gpr::optim::runForceStopCertificate(
            measure_once,
            [&]() {
                if (latest.step.size() != climbing.positions.size() ||
                    !latest.step.allFinite())
                    return -1;
                if (!measure_trial(climbing.positions + latest.step)) {
                    ++rejected;
                    return -1;
                }
                std::cout << "[neb] force-stop stencil: one soft-mode step\n";
                return 1;
            },
            plan);
        // The soft-mode steps stay inside the negative well. Leave along
        // the extra negative mode, doubling the displacement, and certify
        // the point that is reached. A following saddle does this itself.
        double length = latest.step.norm();
        Eigen::VectorXd direction =
            latest.step.size() == climbing.positions.size() && length > 0.0
                ? latest.step / length
                : Eigen::VectorXd();
        for (int escape = 0; outcome.needs_min_mode_escape &&
                             escape < gpr::optim::forceStopMinModeEscapes() &&
                             direction.size() == climbing.positions.size();
             ++escape) {
            length *= 2.0;
            const Eigen::VectorXd trial =
                climbing.positions + length * direction;
            if (!measure_trial(trial)) {
                ++rejected;
                break;
            }
            std::cout << "[neb] force-stop stencil: min-mode escape\n";
            const gpr::optim::ForceStopMeasurement measured = measure_once();
            outcome.calls += measured.calls + 1;
            outcome.measurements += 1;
            outcome.measured = measured.measured;
            outcome.higher_order = measured.higher_order;
            outcome.first_order = measured.measured && measured.first_order &&
                                  !measured.higher_order;
            outcome.certified = gpr::optim::forceStopStencilCertifies(
                measured.measured, outcome.first_order);
            outcome.needs_min_mode_escape = measured.measured &&
                                            measured.higher_order &&
                                            !outcome.certified;
            // Keep the grown length. The new stencil's step is one finite
            // difference, and resetting to it walks in place.
            if (latest.step.size() == direction.size() &&
                latest.step.norm() > 0.0)
                direction = latest.step / latest.step.norm();
        }
        // The certificate counts successful steps via the refinement
        // callback. A rejected step also costs a provider evaluation.
        outcome.calls += rejected;
    }
    result.force_stop_certificate_calls = earlier_calls + outcome.calls;
    result.oracle_calls += outcome.calls;
    result.oracle_calls_validation += outcome.calls;
    // The soft-mode and escape steps move the climbing image and measure
    // it. The force stop held at the geometry the band stopped on, not at
    // the one those steps reached: a first-order index there does not make
    // it stationary. Report its measured force, and when that is above the
    // tolerance give the stepped band back to the search.
    if (!config.saddle_stage_follows && climbing.evaluated &&
        (climbing.positions - stopped_at).norm() > 0.0) {
        const double force = path.saddleForce(image);
        result.returned_true_force = force;
        if (!(std::isfinite(force) && force < config.conv_tol)) {
            std::cout << "[neb] force-stop stencil: the stepped image has"
                      << " force=" << force
                      << " above tolerance=" << config.conv_tol
                      << "; the band resumes\n";
            result.force_stop_certified = false;
            result.index_checked = outcome.measured;
            result.index_negative = latest.negative;
            result.index_unresolved = latest.unresolved;
            result.index_resolution = latest.resolution;
            result.index_refused = false;
            result.index_continue = true;
            result.withdrawConvergence();
            return;
        }
    }
    result.force_stop_certified = outcome.certified;
    result.force_stop_positions = stencil.positions;
    result.force_stop_directions = stencil.directions;
    result.force_stop_gradients = stencil.observations.gradient;
    result.force_stop_energies = Eigen::Map<const Eigen::VectorXd>(
        stencil.observations.energy.data(),
        static_cast<Eigen::Index>(stencil.observations.energy.size()));
    result.force_stop_displacement = stencil.displacement;
    result.force_stop_center_reused = stencil.center_reused;
    result.force_stop_wall_s = stencil.wall_seconds;
    result.force_stop_modes = outcome.handed.lowest_modes;
    result.force_stop_inconclusive =
        outcome.measured && !outcome.first_order && !outcome.higher_order;
    result.index_checked = outcome.measured;
    result.index_negative = latest.negative;
    result.index_unresolved = latest.unresolved;
    result.index_resolution = latest.resolution;
    result.index_continue = false;
    result.force_stop_hand_off = outcome.hand_off;
    if (config.saddle_stage_follows && outcome.measured && !outcome.certified &&
        (outcome.higher_order || result.force_stop_inconclusive))
        result.force_stop_hand_off = true;
    // Every mode is resolved and none is negative: the image rests in a
    // minimum, and its small force is not that of a saddle. The final stage
    // goes on to the barrier beside it. A following saddle receives the
    // stencil and leaves the minimum by itself.
    if (!config.saddle_stage_follows && outcome.measured &&
        latest.positive > 0 && latest.negative == 0 && latest.unresolved == 0) {
        const Eigen::MatrixXd min_hessian =
            stencil_mode == gpr::optim::VibrationalStencil::Lanczos
                ? lanczosApproxHessian(climbing.positions.size(),
                                       latest.curvatures, lanczos_modes)
                : stencilHessianColumns(stencil);
        const bool resumes = detail::leaveMinimum(path, image, min_hessian);
        std::cout << "[neb] force-stop stencil: the image is in a minimum;"
                  << " step=" << (climbing.positions - stopped_at).norm()
                  << (resumes ? "; the band resumes"
                              : "; the band has no higher point")
                  << "\n";
        result.force_stop_inconclusive = false;
        result.index_continue = resumes;
        result.index_refused = !resumes;
        result.withdrawConvergence();
        return;
    }
    // The band is the final stage. A higher-order stencil that the soft
    // refinement did not repair is not a saddle. A following saddle keeps
    // the force stop and receives the climbing image instead.
    result.index_refused = !result.force_stop_hand_off && outcome.measured &&
                           outcome.higher_order && !outcome.certified;
    if (result.index_refused) {
        result.withdrawConvergence();
    }
    // The same adaptive certificate the dimer uses. A final-stage band
    // records its probes so the written stencil carries the index evidence.
    // A following saddle owns that measurement and must not repeat it.
    const Eigen::MatrixXd final_columns =
        stencil_mode != gpr::optim::VibrationalStencil::Lanczos &&
                !config.saddle_stage_follows && !result.force_stop_deferred &&
                frame.usable &&
                frame.masses.size() * 3 == climbing.positions.size()
            ? stencilHessianColumns(stencil)
            : Eigen::MatrixXd();
    if (final_columns.rows() == climbing.positions.size()) {
        const Eigen::MatrixXd& columns = final_columns;
        const auto index = stencilIndex(frame, columns, climbing.positions,
                                        stencil.directions);
        int probes = 0;
        const auto gradients = [&](const Eigen::MatrixXd& points) {
            const auto positions = detail::broadcastRootArray(points);
            probes += static_cast<int>(positions.cols());
            auto observed = detail::evaluateOwnedOraclePositions(
                positions, oracle, &config.batch_oracle,
                config.oracle_batch_chunk);
            if (!observed.complete(positions.cols())) return Eigen::MatrixXd();
            return std::move(observed.gradient);
        };
        const auto certificate = gpr::optim::certifyAdaptiveStencilIndex(
            index, climbing.positions, frame.masses, step, gradients);
        result.force_stop_certificate_calls += probes;
        result.oracle_calls += probes;
        result.oracle_calls_validation += probes;
        if (certificate.refinement_points.cols() > 0 &&
            certificate.refinement_gradients.rows() ==
                certificate.refinement_points.cols()) {
            result.force_stop_refinement_positions =
                certificate.refinement_points.transpose();
            result.force_stop_refinement_gradients =
                certificate.refinement_gradients;
            result.force_stop_negative_upper = certificate.negative_upper;
            result.force_stop_positive_lower = certificate.positive_lower;
            result.force_stop_negative_pair_upper =
                certificate.negative_pair_upper;
            result.force_stop_refinement_recorded = true;
            result.force_stop_refinement_higher_order =
                certificate.higher_order;
            result.force_stop_certified =
                certificate.first_order && !certificate.higher_order;
            // The coarse stencil may be unresolved. A later bound that
            // fixes the index replaces that flag, so the summary and the
            // file do not keep calling a resolved saddle unresolved.
            if (result.force_stop_certified || certificate.higher_order)
                result.force_stop_inconclusive = false;
            if (certificate.higher_order && !certificate.first_order &&
                !result.force_stop_hand_off) {
                bool stepped = false;
                if (!config.saddle_stage_follows &&
                    certificate.escape.size() == climbing.positions.size() &&
                    certificate.escape.allFinite() &&
                    frame.masses.size() * 3 == climbing.positions.size()) {
                    Eigen::VectorXd escape_dir =
                        certificate.escape.cwiseQuotient(
                            gpr::optim::cartesianMassRoots(frame.masses));
                    const double escape_norm = escape_dir.norm();
                    if (std::isfinite(escape_norm) && escape_norm > 0.0) {
                        escape_dir /= escape_norm;
                        if (climbing.gradient.size() == escape_dir.size() &&
                            climbing.gradient.allFinite() &&
                            climbing.gradient.dot(escape_dir) > 0.0)
                            escape_dir = -escape_dir;
                        const double move = config.lbfgs_max_move > 0.0
                                                ? config.lbfgs_max_move
                                                : 0.1;
                        const double escape_len = std::max(move, 4.0 * step);
                        const Eigen::VectorXd trial =
                            climbing.positions + escape_len * escape_dir;
                        result.force_stop_certificate_calls += 1;
                        result.oracle_calls += 1;
                        result.oracle_calls_validation += 1;
                        if (measure_trial(trial)) {
                            const double force = path.saddleForce(image);
                            result.returned_true_force = force;
                            result.force_stop_certified = false;
                            result.index_refused = false;
                            result.index_continue = true;
                            result.withdrawConvergence();
                            stepped = true;
                            std::cout
                                << "[neb] force-stop stencil: adaptive"
                                << " higher-order escape step=" << escape_len
                                << " force=" << force << "; the band resumes\n";
                        }
                    }
                }
                if (!stepped) {
                    result.index_refused = true;
                    result.withdrawConvergence();
                }
            }
        }
    }
    if (latest.measured &&
        (latest.curvatures.size() == 0 || !latest.curvatures.allFinite())) {
        // Not a certificate. It is also not a refusal of a band that
        // already met the force tolerance: clearing converged here left
        // the returned true force unset.
        result.force_stop_certified = false;
        std::cout << "[neb] vibrational index: non-finite spectrum\n";
    }
}

int vibrationalIndexOuterBudget(const GPNEBConfig& config, int n_images)
{
    if (config.outer_budget_per_image && n_images > 0) {
        const long cap = static_cast<long>(config.max_outer_iter) * n_images;
        return static_cast<int>(
            std::min<long>(cap, std::numeric_limits<int>::max()));
    }
    return config.max_outer_iter;
}

}  // namespace gpr::neb
