// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_POTENTIALS_ORACLEBATCH_H_
#define GPR_POTENTIALS_ORACLEBATCH_H_

#include <Eigen/Dense>
#include <string>
#include <vector>

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#endif

/**
 * @file OracleBatch.h
 * @brief One step's oracle points shared out over the ranks of a
 * communicator, with a layout-independent owner map.
 *
 * Every band image, stencil displacement and probe a step needs is one
 * point of a batch. The batch is cut into groups; each group is owned by
 * one rank and evaluated there in one call, through the potential's batch
 * surface where it has one. The owner map is a function of the point
 * index and the layout alone, so the point a rank evaluates never depends
 * on timing, and the values every rank holds afterwards are the owner's
 * values bit for bit. A bitwise union preserves each owner's binary64
 * representation, including signed zero.
 *
 * Two policies decide the groups, see OracleBatchLayout::chunk. A failure
 * on any owner is agreed on by every rank before a value collective, so
 * no rank waits in a reduction for a rank that left through an exception.
 */
namespace pot {

#ifdef GPR_HAVE_MPI
using OracleBatchComm = MPI_Comm;
#else
using OracleBatchComm = int;
#endif

/// The communicator of the whole run, or the no-MPI placeholder.
OracleBatchComm oracleBatchWorld() noexcept;

/// How a step's oracle points are shared out.
struct OracleBatchLayout {
    int rank = 0;
    int nprocs = 1;
    /// 0: point i belongs to rank (i + owner_offset) % nprocs and every
    /// point a rank owns forms one batch call. An engine that loops over
    /// its batch then gives the same values at every layout.
    /// K > 0: contiguous chunks of K points, chunk c owned by rank
    /// (c + owner_offset) % nprocs, one batch call per chunk. An engine
    /// whose batched forward depends on the batch composition (a UMA
    /// band package traced at a fixed batch size) then sees the same
    /// chunks at every layout once K is that batch size.
    Eigen::Index chunk = 0;
    /// Rotation of the owner map, applied when more than one point is
    /// shared out. A lone point always sits on the root, so the root's
    /// engine instance stays the warm one for the common single call.
    int owner_offset = 0;
    OracleBatchComm comm = oracleBatchWorld();

    /// The layout of the running communicator (rank 0 of 1 without MPI).
    static OracleBatchLayout world(Eigen::Index chunk = 0,
                                   int owner_offset = 0);
};

/// Owner rank of one point of a batch of @p count points.
int oracleBatchOwner(Eigen::Index point, Eigen::Index count,
                     const OracleBatchLayout& layout) noexcept;

/// The groups this rank evaluates, each one batch call, in point order.
std::vector<std::vector<Eigen::Index>> ownedOracleGroups(
    Eigen::Index count, const OracleBatchLayout& layout);

/// What one rank reports about its groups before the value collectives.
enum class OracleBatchStatus : int {
    Ok = 0,
    /// A geometry was refused or a value was not finite; message set.
    Failed = 1,
    /// The oracle asked for a session restart; takes precedence.
    Restart = 2,
    /// The enclosing search deadline expired; no further point may start.
    WallClockLimit = 3,
};

struct OracleBatchOutcome {
    OracleBatchStatus status = OracleBatchStatus::Ok;
    /// The failing owner's message, identical on every rank.
    std::string message;
    /// The lowest rank that failed, or -1.
    int owner = -1;
};

/// Collective agreement on the batch's status: the highest status wins
/// and the message of the lowest failing rank reaches every rank.
OracleBatchOutcome agreeOracleBatchStatus(OracleBatchStatus local_status,
                                          const std::string& local_message,
                                          const OracleBatchLayout& layout);

/// Union of the owners' values. Entries a rank does not own must be zero
/// positive zero on entry; the bitwise union preserves the owner's bits. The
/// time spent in the collectives is added to @p communication_seconds when
/// given.
void allreduceOwnedOracleValues(std::vector<double>& energies,
                                Eigen::MatrixXd& gradients,
                                const OracleBatchLayout& layout,
                                double* communication_seconds = nullptr);

/// Union of the owners' acceptance mask. A zero entry contributes no
/// bits, so a point stays accepted only when its owner accepted it.
/// Every rank enters the collective. A caller that cannot keep a
/// partial batch throws on the agreed failure and does not call this.
void allreduceOwnedOracleMask(std::vector<char>& accepted,
                              const OracleBatchLayout& layout);

}  // namespace pot

#endif  // GPR_POTENTIALS_ORACLEBATCH_H_
