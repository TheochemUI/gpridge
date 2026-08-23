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
/// local model needs. The archive makes pruning non-destructive --
/// every oracle evaluation is persisted as a spec CON frame
/// (positions, forces, energy) in an LMDB-backed readcon-db corpus
/// beside the run, and image models re-select archived rows through
/// the corpus indexes plus a geometric filter on the caller's side.
///
/// CON stores forces; the GP trains on gradients. The sign flip
/// happens exactly once in each direction, here.

#ifdef USE_READCON_DB

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "readcon-db.h"

#include "../../data_types/Coord.h"
#include "../../structures/Structures.h"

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
        : dir_(dir), atomic_numbers_(std::move(atomic_numbers)), box_(box)
    {
        std::filesystem::create_directories(dir_);
        corpus_path_ = dir_ + "/observations.rdb";
        if (rkrdb_open(corpus_path_.c_str(), &corpus_) != RKRDB_OK) {
            throw std::runtime_error(
                "ObservationArchive: rkrdb_open failed at " + corpus_path_);
        }
        // Continue trajectory ids across restarts: every stored frame
        // lives in its own single-frame trajectory.
        if (rkrdb_select_basic(corpus_, -1, nullptr, 0, 0, 0) == RKRDB_OK) {
            const int n = rkrdb_result_count(corpus_);
            next_traj_ = n > 0 ? static_cast<uint64_t>(n) : 0;
        }
        pending_path_ = dir_ + "/.pending.con";
    }

    ~ObservationArchive()
    {
        if (corpus_ != static_cast<size_t>(-1)) (void)rkrdb_close(corpus_);
    }

    ObservationArchive(const ObservationArchive&) = delete;
    ObservationArchive& operator=(const ObservationArchive&) = delete;

    [[nodiscard]] uint64_t size() const noexcept
    {
        return next_traj_;
    }

    /// Persist one oracle evaluation. Returns false (and keeps the
    /// run alive) on any archive-side failure: the archive is a
    /// recorder, never a gate on the science path.
    bool append(const Eigen::VectorXd& positions, double energy,
                const Eigen::VectorXd& gradient) noexcept
    {
        try {
            writeConFrame(pending_path_, positions, energy, gradient);
            uint32_t n_frames = 0;
            if (rkrdb_append_trajectory(corpus_, next_traj_,
                                        pending_path_.c_str(),
                                        &n_frames) != RKRDB_OK ||
                n_frames == 0) {
                return false;
            }
            ++next_traj_;
            return true;
        } catch (...) {
            return false;
        }
    }

    /// Fetch every archived row for this composition, up to \p limit
    /// (0 = no limit). Geometric relevance filtering is the caller's
    /// job; the corpus indexes only composition and metadata.
    [[nodiscard]] std::vector<ArchivedRow> fetchAll(
        uint32_t limit = 0) const noexcept
    {
        std::vector<ArchivedRow> rows;
        const auto natoms = static_cast<uint32_t>(atomic_numbers_.size());
        if (rkrdb_select_basic(corpus_, -1, nullptr, natoms, natoms,
                               limit) != RKRDB_OK) {
            return rows;
        }
        const int count = rkrdb_result_count(corpus_);
        rows.reserve(static_cast<std::size_t>(count > 0 ? count : 0));
        for (int i = 0; i < count; ++i) {
            uint64_t traj = 0;
            uint32_t frame = 0;
            if (rkrdb_result_key(corpus_, static_cast<size_t>(i), &traj,
                                 &frame) != RKRDB_OK) {
                continue;
            }
            ArchivedRow row;
            if (!fetchRow(traj, frame, row)) continue;
            rows.push_back(std::move(row));
        }
        return rows;
    }

private:
    [[nodiscard]] bool fetchRow(uint64_t traj, uint32_t frame,
                                ArchivedRow& row) const noexcept
    {
        const auto natoms = static_cast<uint32_t>(atomic_numbers_.size());
        std::vector<double> xyz(static_cast<std::size_t>(natoms) * 3);
        uint32_t got = 0;
        if (rkrdb_get_positions(corpus_, traj, frame, xyz.data(), natoms,
                                &got) != RKRDB_OK ||
            got != natoms) {
            return false;
        }
        row.positions = Eigen::Map<Eigen::VectorXd>(
            xyz.data(), static_cast<Eigen::Index>(xyz.size()));
        uint8_t has_forces = 0;
        std::vector<double> f(xyz.size());
        if (rkrdb_get_forces(corpus_, traj, frame, f.data(), natoms, &got,
                             &has_forces) != RKRDB_OK ||
            !has_forces || got != natoms) {
            return false;
        }
        // CON forces -> GP gradient.
        row.gradient = -Eigen::Map<Eigen::VectorXd>(
            f.data(), static_cast<Eigen::Index>(f.size()));
        char buf[65536];
        if (rkrdb_get_frame_text(corpus_, traj, frame, buf, sizeof(buf)) !=
            RKRDB_OK) {
            return false;
        }
        return parseEnergy(buf, row.energy);
    }

    static bool parseEnergy(const char* text, double& energy) noexcept
    {
        const std::string s(text);
        const auto key = s.find("\"energy\":");
        if (key == std::string::npos) return false;
        energy = std::strtod(s.c_str() + key + 9, nullptr);
        return std::isfinite(energy);
    }

    void writeConFrame(const std::string& path,
                       const Eigen::VectorXd& positions, double energy,
                       const Eigen::VectorXd& gradient) const
    {
        // Group atoms by element in position order, matching the CON
        // component layout. Forces are the negated gradient.
        std::map<int, std::vector<int>> by_z;
        for (std::size_t i = 0; i < atomic_numbers_.size(); ++i) {
            by_z[atomic_numbers_[i]].push_back(static_cast<int>(i));
        }
        std::ofstream out(path, std::ios::trunc);
        if (!out) {
            throw std::runtime_error("ObservationArchive: cannot write " +
                                     path);
        }
        char meta[256];
        std::snprintf(meta, sizeof(meta),
                      "{\"con_spec_version\":2,\"sections\":[\"forces\"],"
                      "\"energy\":%.17g}",
                      energy);
        out << "gpr_optim observation archive\n" << meta << "\n";
        char line[256];
        std::snprintf(line, sizeof(line), "%.6f\t%.6f\t%.6f\n", box_[0],
                      box_[4], box_[8]);
        out << line << "90.000000\t90.000000\t90.000000\n0 0\n0 0 1\n";
        out << by_z.size() << "\n";
        std::string counts;
        std::string masses;
        for (const auto& [z, idx]: by_z) {
            counts += std::to_string(idx.size()) + " ";
            masses += std::to_string(z) + ".0 ";
        }
        out << counts << "\n" << masses << "\n";
        auto write_blocks = [&](const char* label, double sign,
                                const Eigen::VectorXd& v) {
            for (const auto& [z, idx]: by_z) {
                out << symbolFor(z) << "\n"
                    << label << "\n";
                for (const int a: idx) {
                    std::snprintf(line, sizeof(line),
                                  "%.17g %.17g %.17g 0 %d\n",
                                  sign * v(3 * a), sign * v(3 * a + 1),
                                  sign * v(3 * a + 2), a);
                    out << line;
                }
            }
        };
        write_blocks("Coordinates of Component", 1.0, positions);
        out << "\n";
        write_blocks("Forces of Component", -1.0, gradient);
    }

    static const char* symbolFor(int z) noexcept
    {
        static const std::map<int, const char*> table = {
            {1, "H"},   {6, "C"},   {7, "N"},  {8, "O"},  {9, "F"},
            {14, "Si"}, {15, "P"},  {16, "S"}, {17, "Cl"}, {29, "Cu"}};
        const auto it = table.find(z);
        return it != table.end() ? it->second : "X";
    }

    std::string dir_;
    std::string corpus_path_;
    std::string pending_path_;
    std::vector<int> atomic_numbers_;
    std::array<double, 9> box_{};
    size_t corpus_ = static_cast<size_t>(-1);
    uint64_t next_traj_ = 0;
};

} /* namespace neb */
} /* namespace gpr */

#endif /* USE_READCON_DB */
