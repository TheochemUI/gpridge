#pragma once
// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/// \file ObservationArchive.h
/// readcon-db-backed archive of every sampled configuration.
///
/// The double-GP band keeps two kinds of active training sets: the
/// global model's and each activated single-image model's, and both
/// are adaptively pruned. Pruning bounds the O(n^3) refits, but the
/// active sets are disjoint views over what the oracle paid for: a
/// row the global pruner drops may later be exactly what one image's
/// local model needs. The archive makes pruning non-destructive.
///
/// The implementation lives upstream in readcon-db's archive module
/// (rkrdb_archive_*): a dedicated writer thread drains an append
/// queue, frames serialize at full f64 precision, and fetch returns
/// rows in caller atom order. This wrapper only adds RAII and the one
/// domain convention: CON stores forces, the GP trains on gradients,
/// and the sign flips exactly once in each direction, here.

#ifdef USE_READCON_DB

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "readcon-db.h"

namespace gpr {
namespace neb {

class ObservationArchive {
public:
    struct ArchivedRow {
        Eigen::VectorXd positions;
        double energy = 0.0;
        Eigen::VectorXd gradient;
    };

    /// Open (or create) the corpus at \p dir. \p atomic_numbers is the
    /// per-atom Z list in position order; \p box is the 3x3 row-major
    /// cell. Both are fixed for a run, matching the band's fixed
    /// composition.
    ObservationArchive(const std::string& dir,
                       std::vector<int> atomic_numbers,
                       const std::array<double, 9>& box)
        : natoms_(atomic_numbers.size())
    {
        std::vector<uint32_t> z;
        z.reserve(atomic_numbers.size());
        for (const int zi: atomic_numbers) {
            z.push_back(static_cast<uint32_t>(zi));
        }
        const double cell3[3] = {box[0], box[4], box[8]};
        if (rkrdb_archive_open(dir.c_str(), z.data(),
                               static_cast<uint32_t>(z.size()), cell3,
                               &id_) != RKRDB_OK) {
            throw std::runtime_error(
                "ObservationArchive: rkrdb_archive_open failed at " + dir);
        }
        open_ = true;
    }

    ~ObservationArchive()
    {
        if (open_) (void)rkrdb_archive_close(id_);
    }

    ObservationArchive(const ObservationArchive&) = delete;
    ObservationArchive& operator=(const ObservationArchive&) = delete;

    /// Rows accepted so far, in-flight writer rows included (prior
    /// runs too): the refresh key. Committed rows come from
    /// fetchAll's own flushed count.
    [[nodiscard]] uint64_t size() const noexcept
    {
        uint64_t count = 0;
        (void)rkrdb_archive_appended(id_, &count);
        return count;
    }

    /// Enqueue one oracle evaluation on the upstream writer thread.
    /// Never blocks on disk and never gates the science path.
    bool append(const Eigen::VectorXd& positions, double energy,
                const Eigen::VectorXd& gradient) noexcept
    {
        try {
            // GP gradient -> CON forces.
            const Eigen::VectorXd forces = -gradient;
            return rkrdb_archive_append(id_, positions.data(), forces.data(),
                                        energy) == RKRDB_OK;
        } catch (...) {
            return false;
        }
    }

    /// Fetch every archived row for this composition, up to \p limit
    /// (0 = no limit), draining the writer queue first. Geometric
    /// relevance filtering is the caller's job.
    [[nodiscard]] std::vector<ArchivedRow> fetchAll(
        uint32_t limit = 0) const noexcept
    {
        std::vector<ArchivedRow> rows;
        (void)rkrdb_archive_flush(id_);
        uint64_t count = 0;
        if (rkrdb_archive_count(id_, &count) != RKRDB_OK) return rows;
        if (limit != 0 && count > limit) count = limit;
        std::vector<double> pos(3 * natoms_);
        std::vector<double> forces(3 * natoms_);
        rows.reserve(static_cast<std::size_t>(count));
        for (uint64_t i = 0; i < count; ++i) {
            double energy = 0.0;
            if (rkrdb_archive_fetch(id_, i, pos.data(), forces.data(),
                                    static_cast<uint32_t>(natoms_),
                                    &energy) != RKRDB_OK) {
                continue;
            }
            ArchivedRow row;
            row.positions = Eigen::Map<Eigen::VectorXd>(
                pos.data(), static_cast<Eigen::Index>(pos.size()));
            // CON forces -> GP gradient.
            row.gradient = -Eigen::Map<Eigen::VectorXd>(
                forces.data(), static_cast<Eigen::Index>(forces.size()));
            row.energy = energy;
            rows.push_back(std::move(row));
        }
        return rows;
    }

private:
    std::size_t natoms_ = 0;
    size_t id_ = static_cast<size_t>(-1);
    bool open_ = false;
};

} /* namespace neb */
} /* namespace gpr */

#endif /* USE_READCON_DB */
