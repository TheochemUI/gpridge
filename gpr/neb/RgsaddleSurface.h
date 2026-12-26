// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_RGSADDLE_SURFACE_H_
#define GPR_NEB_RGSADDLE_SURFACE_H_

#include <algorithm>
#include <limits>
#include <new>

#include "rgsaddle_c_abi.h"
#include "structures/Structures.h"

namespace gpr::neb::detail {

/// @brief Evaluate one surface request and publish only complete results.
///
/// Check the entire input before an active potential can acquire a row.
/// A one-image request gives the band length but carries just one geometry.
/// Each GP observation has one energy and three derivatives per atom.
template <typename Evaluate>
rgsaddle_status_t evaluateSurface(rgsaddle_surface_request_t* req,
                                  Evaluate&& evaluate) noexcept
{
    if (!req || !req->positions || !req->energies || !req->gradients ||
        req->n_images <= 0 || req->n_atoms <= 0)
        return RGSADDLE_NULL_SESSION;
    if (req->version.major != RGSADDLE_ABI_MAJOR) return RGSADDLE_ABI_MISMATCH;
    const auto rows = (req->flags & RGSADDLE_REQ_ONE_IMAGE) ? 1 : req->n_images;
    constexpr auto limit = std::numeric_limits<Index_t>::max();
    if (req->n_atoms > (limit - 1) / 3) return RGSADDLE_SHAPE;
    const auto dof = 3 * req->n_atoms;
    if (rows > limit / (dof + 1)) return RGSADDLE_SHAPE;
    try {
        const Eigen::Map<const Coord> positions(req->positions, rows, dof);
        if (!positions.allFinite()) return RGSADDLE_NON_FINITE;
        Observation batch;
        const auto status = evaluate(positions, batch);
        if (status != RGSADDLE_OK) return status;
        if (batch.E.size() != rows || batch.G.rows() != rows ||
            batch.G.cols() != dof)
            return RGSADDLE_SURFACE_FAILED;
        if (!batch.E.allFinite() || !batch.G.allFinite())
            return RGSADDLE_NON_FINITE;
        std::copy_n(batch.E.data(), rows, req->energies);
        std::copy_n(batch.G.data(), batch.G.size(), req->gradients);
        return RGSADDLE_OK;
    } catch (const std::bad_alloc&) {
        return RGSADDLE_ALLOC;
    } catch (...) {
        return RGSADDLE_SURFACE_FAILED;
    }
}

}  // namespace gpr::neb::detail

#endif  // GPR_NEB_RGSADDLE_SURFACE_H_
