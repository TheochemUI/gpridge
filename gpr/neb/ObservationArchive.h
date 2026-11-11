#pragma once
// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/linalg/MpiContext.h"
#include "managers/io/ReadconDbAbi.h"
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
    /// composition. With an explicit process group, rank zero owns the
    /// writer; construction, size(), and fetchAll() are collective on that
    /// communicator. The caller owns its lifetime. append() performs no MPI.
    ObservationArchive(
        const std::string& dir, std::vector<int> atomic_numbers,
        const std::array<double, 9>& box,
        linalg::MpiContext process_group = linalg::MpiContext::local())
        : natoms_(atomic_numbers.size()),
          process_group_(process_group),
          bits_path_(dir + "/energy-bits")
    {
        ::gpr::readcon_db_abi::requireCompatibleLibrary();
        std::vector<uint32_t> z;
        z.reserve(atomic_numbers.size());
        for (const int zi: atomic_numbers) {
            z.push_back(static_cast<uint32_t>(zi));
        }
        const double cell3[3] = {box[0], box[4], box[8]};
        int status = RKRDB_OK;
        if (process_group_.rank == 0) {
            status = rkrdb_archive_open(dir.c_str(), z.data(),
                                        static_cast<uint32_t>(z.size()), cell3,
                                        &id_);
            open_ = status == RKRDB_OK;
            if (open_) loadEnergyBits();
        }
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
        if (process_group_.is_distributed())
            MPI_Bcast(&status, 1, MPI_INT, 0, process_group_.comm);
#endif
        if (status != RKRDB_OK) {
            throw std::runtime_error(
                "ObservationArchive: rkrdb_archive_open failed at " + dir);
        }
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
        if (open_) (void)rkrdb_archive_appended(id_, &count);
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
        if (process_group_.is_distributed())
            MPI_Bcast(&count, 1, MPI_UINT64_T, 0, process_group_.comm);
#endif
        return count;
    }

    /// Enqueue one oracle evaluation on the upstream writer thread.
    /// Never blocks on disk and never gates the science path.
    bool append(const Eigen::VectorXd& positions, double energy,
                const Eigen::VectorXd& gradient) noexcept
    {
        if (process_group_.rank != 0) return true;
        if (positions.size() != static_cast<Eigen::Index>(3 * natoms_) ||
            gradient.size() != positions.size())
            return false;
        try {
            // GP gradient -> CON forces.
            const Eigen::VectorXd forces = -gradient;
            if (rkrdb_archive_append(id_, positions.data(), forces.data(),
                                     energy) != RKRDB_OK)
                return false;
            rememberEnergyBits(energy);
            return true;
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
        return fetchFrom(0, limit);
    }

    /// Fetch the archived rows from index \p first onward (append order),
    /// up to \p limit of them (0 = no limit). A session that joins an
    /// archive already holding rows passes the size() it saw on joining,
    /// so it reads back only what it appended itself.
    [[nodiscard]] std::vector<ArchivedRow> fetchFrom(
        uint64_t first, uint32_t limit = 0) const noexcept
    {
        std::vector<ArchivedRow> rows;
        if (open_) rows = fetchLocal(first, limit);
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
        if (process_group_.is_distributed()) {
            uint64_t count = rows.size();
            MPI_Bcast(&count, 1, MPI_UINT64_T, 0, process_group_.comm);
            const std::size_t dof = 3 * natoms_;
            const std::size_t stride = 1 + 2 * dof;
            std::vector<double> packed(count * stride);
            if (process_group_.rank == 0) {
                for (std::size_t i = 0; i < rows.size(); ++i) {
                    double* row = packed.data() + i * stride;
                    row[0] = rows[i].energy;
                    std::copy_n(rows[i].positions.data(), dof, row + 1);
                    std::copy_n(rows[i].gradient.data(), dof, row + 1 + dof);
                }
            }
            for (std::size_t offset = 0; offset < packed.size();) {
                const int chunk = static_cast<int>(std::min(
                    packed.size() - offset,
                    static_cast<std::size_t>(std::numeric_limits<int>::max())));
                MPI_Bcast(packed.data() + offset, chunk, MPI_DOUBLE, 0,
                          process_group_.comm);
                offset += static_cast<std::size_t>(chunk);
            }
            if (process_group_.rank != 0) {
                rows.reserve(count);
                for (std::size_t i = 0; i < count; ++i) {
                    const double* row = packed.data() + i * stride;
                    rows.push_back(
                        {Eigen::Map<const Eigen::VectorXd>(row + 1, dof),
                         row[0],
                         Eigen::Map<const Eigen::VectorXd>(row + 1 + dof,
                                                           dof)});
                }
            }
        }
#endif
        return rows;
    }

private:
    [[nodiscard]] std::vector<ArchivedRow> fetchLocal(uint64_t first,
                                                      uint32_t limit) const
    {
        std::vector<ArchivedRow> rows;
        (void)rkrdb_archive_flush(id_);
        uint64_t count = 0;
        if (rkrdb_archive_count(id_, &count) != RKRDB_OK) return rows;
        if (first >= count) return rows;
        if (limit != 0 && count - first > limit) count = first + limit;
        std::vector<double> pos(3 * natoms_);
        std::vector<double> forces(3 * natoms_);
        rows.reserve(static_cast<std::size_t>(count - first));
        for (uint64_t i = first; i < count; ++i) {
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
            if (i < energy_bits_.size()) {
                const std::optional<std::uint64_t>& bits =
                    energy_bits_[static_cast<std::size_t>(i)];
                if (bits.has_value())
                    std::memcpy(&energy, &*bits, sizeof(energy));
            }
            row.energy = energy;
            rows.push_back(std::move(row));
        }
        return rows;
    }

    void loadEnergyBits()
    {
        std::ifstream in(bits_path_);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) {
                energy_bits_.emplace_back();
                continue;
            }
            energy_bits_.emplace_back(std::stoull(line, nullptr, 16));
        }
    }

    void rememberEnergyBits(double energy)
    {
        std::uint64_t appended = 0;
        if (rkrdb_archive_appended(id_, &appended) != RKRDB_OK ||
            appended == 0)
            return;
        const std::size_t row = static_cast<std::size_t>(appended - 1);
        if (energy_bits_.size() <= row) energy_bits_.resize(row + 1);
        std::uint64_t bits = 0;
        std::memcpy(&bits, &energy, sizeof(bits));
        energy_bits_[row] = bits;
        std::ofstream out(bits_path_, std::ios::trunc);
        if (!out) return;
        for (const std::optional<std::uint64_t>& slot: energy_bits_) {
            if (slot.has_value()) out << std::hex << *slot;
            out << '\n';
        }
    }

    std::size_t natoms_ = 0;
    linalg::MpiContext process_group_;
    std::string bits_path_;
    std::vector<std::optional<std::uint64_t>> energy_bits_;
    size_t id_ = static_cast<size_t>(-1);
    bool open_ = false;
};

} /* namespace neb */
} /* namespace gpr */

#endif /* USE_READCON_DB */
