// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "TiledFactor.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "../DenseFactorOperations.h"
#include "DeviceAlgebra.h"

namespace gpr::linalg::linop {

namespace {

std::uint64_t packedBytes(Eigen::Index order)
{
    const auto n = static_cast<std::uint64_t>(order);
    return n * (n + 1) / 2 * sizeof(double);
}

}  // namespace

TiledFactorPlan planTiledFactor(Eigen::Index order, std::uint64_t panel_bytes)
{
    if (order < 0 || panel_bytes == 0)
        throw std::invalid_argument(
            "tiled factor plan needs an order and a budget");
    TiledFactorPlan plan;
    plan.order = order;
    const std::uint64_t row =
        static_cast<std::uint64_t>(order) * sizeof(double);
    std::uint64_t columns = row == 0 ? 1 : panel_bytes / row;
    if (columns < 1) columns = 1;
    if (order > 0 && columns > static_cast<std::uint64_t>(order))
        columns = static_cast<std::uint64_t>(order);
    plan.panel = static_cast<Eigen::Index>(columns);
    plan.logical_packed_bytes = packedBytes(order);
    const auto panel = static_cast<std::uint64_t>(plan.panel);
    const auto n = static_cast<std::uint64_t>(order);
    // Two streamed panels and the diagonal block that is factored in place.
    plan.resident_bytes = (2 * panel * n + panel * panel) * sizeof(double);
    return plan;
}

TiledCholeskyFactor::~TiledCholeskyFactor()
{
    if (owns_directory_ && !directory_.empty())
        std::filesystem::remove_all(directory_);
}

bool TiledCholeskyFactor::factor(const SymmetricOperator& op,
                                 std::uint64_t panel_bytes,
                                 const std::filesystem::path& directory)
{
    if (owns_directory_ && !directory_.empty())
        std::filesystem::remove_all(directory_);
    panels_.clear();
    factored_ = false;
    training_factor_ = false;
    log_determinant_ = 0.0;
    resident_high_water_ = 0;
    plan_ = planTiledFactor(op.order(), panel_bytes);
    directory_ = directory;
    std::filesystem::create_directories(directory_);
    owns_directory_ = true;
    const Eigen::Index n = op.order();
    const Eigen::Index width = plan_.panel;
    for (Eigen::Index start = 0; start < n; start += width) {
        const Eigen::Index columns = std::min(width, n - start);
        const Eigen::Index height = n - start;
        Eigen::MatrixXd panel;
        op.writeTile(start, start, height, columns, panel);
        std::uint64_t held =
            static_cast<std::uint64_t>(panel.size()) * sizeof(double);
        for (const Panel& previous: panels_) {
            Eigen::MatrixXd trail = readRows(previous, start, n);
            held += static_cast<std::uint64_t>(trail.size()) * sizeof(double);
            resident_high_water_ = std::max(resident_high_water_, held);
#if defined(GPR_LINALG_KOKKOS)
            if (!kokkosSchurUpdate(panel, trail))
                throw std::logic_error(
                    "Kokkos panel update has no host fallback");
#else
            const Eigen::MatrixXd head = trail.topRows(columns);
            panel.noalias() -= trail * head.transpose();
#endif
            held -= static_cast<std::uint64_t>(trail.size()) * sizeof(double);
        }
        Eigen::MatrixXd stored;
#if defined(GPR_LINALG_KOKKOS)
        if (!kokkosPanelFactor(panel, columns, log_determinant_)) return false;
        stored = panel;
#else
        Eigen::LLT<Eigen::MatrixXd> chol(panel.topRows(columns));
        if (chol.info() != Eigen::Success) return false;
        const Eigen::MatrixXd diagonal = chol.matrixL();
        stored.resize(height, columns);
        stored.topRows(columns) = diagonal;
        if (height > columns) {
            const Eigen::MatrixXd below = panel.bottomRows(height - columns);
            stored.bottomRows(height - columns) =
                diagonal.triangularView<Eigen::Lower>()
                    .solve(below.transpose())
                    .transpose();
        }
        const auto pivots = stored.diagonal().head(columns);
        if (!(pivots.array() > 0.0).all()) return false;
        log_determinant_ += 2.0 * pivots.array().log().sum();
#endif
        Panel record;
        record.start = start;
        record.width = columns;
        record.path = directory_ / ("panel-" + std::to_string(start) + ".bin");
        writePanel(record, stored);
        panels_.push_back(std::move(record));
        resident_high_water_ = std::max(
            resident_high_water_,
            static_cast<std::uint64_t>(stored.size()) * sizeof(double));
    }
    factored_ = true;
    return true;
}

bool TiledCholeskyFactor::adoptLower(const Eigen::MatrixXd& lower,
                                     const std::filesystem::path& directory)
{
    if (lower.rows() != lower.cols() || lower.rows() <= 0 ||
        !(lower.diagonal().array() > 0.0).all())
        return false;
    if (owns_directory_ && !directory_.empty())
        std::filesystem::remove_all(directory_);
    panels_.clear();
    factored_ = false;
    training_factor_ = false;
    log_determinant_ = 0.0;
    resident_high_water_ = 0;
    plan_ = planTiledFactor(
        lower.rows(),
        static_cast<std::uint64_t>(lower.rows()) * sizeof(double) + 1);
    plan_.panel = lower.rows();
    directory_ = directory;
    std::filesystem::create_directories(directory_);
    owns_directory_ = true;
    Panel record;
    record.start = 0;
    record.width = lower.rows();
    record.path = directory_ / "panel-0.bin";
    writePanel(record, lower);
    panels_.push_back(std::move(record));
    log_determinant_ = 2.0 * lower.diagonal().array().log().sum();
    resident_high_water_ =
        static_cast<std::uint64_t>(lower.size()) * sizeof(double);
    training_factor_ = true;
    factored_ = true;
    return true;
}

Eigen::Index TiledCholeskyFactor::order() const
{
    return plan_.order;
}

Eigen::MatrixXd TiledCholeskyFactor::readRows(const Panel& panel,
                                              Eigen::Index begin,
                                              Eigen::Index end) const
{
    if (begin < panel.start || end < begin)
        throw std::logic_error("tiled factor panel read is out of range");
    const Eigen::Index height = plan_.order - panel.start;
    const Eigen::Index local = begin - panel.start;
    const Eigen::Index rows = end - begin;
    Eigen::MatrixXd out(rows, panel.width);
    const std::string path = panel.path.string();
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::ostringstream message;
        message << "tiled factor panel is missing: " << path
                << " exists=" << std::filesystem::exists(panel.path)
                << " errno=" << errno << " " << std::strerror(errno);
        throw std::runtime_error(message.str());
    }
    for (Eigen::Index col = 0; col < panel.width; ++col) {
        in.seekg(static_cast<std::streamoff>(
            (static_cast<std::uint64_t>(col) *
                 static_cast<std::uint64_t>(height) +
             static_cast<std::uint64_t>(local)) *
            sizeof(double)));
        in.read(reinterpret_cast<char*>(out.col(col).data()),
                static_cast<std::streamsize>(rows * sizeof(double)));
    }
    if (!in) throw std::runtime_error("tiled factor panel read failed");
    return out;
}

void TiledCholeskyFactor::writePanel(const Panel& panel,
                                     const Eigen::MatrixXd& values) const
{
    std::ofstream out(panel.path, std::ios::binary | std::ios::trunc);
    if (!out)
        throw std::runtime_error("tiled factor panel could not be created");
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(double)));
    if (!out) throw std::runtime_error("tiled factor panel write failed");
}

Eigen::MatrixXd TiledCholeskyFactor::solveColumns(
    const Eigen::MatrixXd& rhs) const
{
    if (!factored_ || rhs.rows() != plan_.order)
        throw std::logic_error("tiled factor is not ready for a solve");
    // One adopted training factor: the same substitution the in-core solve
    // uses, including the team kernel when the library is not in serial mode.
    if (training_factor_) {
        const Eigen::MatrixXd lower = readRows(panels_.front(), 0, plan_.order);
        return ::gpr::linalg::back_solve_mat(
            lower, ::gpr::linalg::forward_solve_mat(lower, rhs));
    }
    Eigen::MatrixXd y = rhs;
    for (const Panel& panel: panels_) {
        const Eigen::MatrixXd stored =
            readRows(panel, panel.start, plan_.order);
#if defined(GPR_LINALG_KOKKOS)
        if (!kokkosPanelSubstitute(y, stored, panel.start, false))
            throw std::logic_error("Kokkos panel solve has no host fallback");
#else
        const Eigen::Index w = panel.width;
        const auto lower = stored.topRows(w).triangularView<Eigen::Lower>();
        const Eigen::MatrixXd forward =
            lower.solve(Eigen::MatrixXd(y.middleRows(panel.start, w)));
        y.middleRows(panel.start, w) = forward;
        if (stored.rows() > w) {
            y.bottomRows(stored.rows() - w).noalias() -=
                stored.bottomRows(stored.rows() - w) *
                y.middleRows(panel.start, w);
        }
#endif
    }
    for (auto it = panels_.rbegin(); it != panels_.rend(); ++it) {
        const Eigen::MatrixXd stored = readRows(*it, it->start, plan_.order);
#if defined(GPR_LINALG_KOKKOS)
        if (!kokkosPanelSubstitute(y, stored, it->start, true))
            throw std::logic_error("Kokkos panel solve has no host fallback");
#else
        const Eigen::Index w = it->width;
        if (stored.rows() > w) {
            y.middleRows(it->start, w).noalias() -=
                stored.bottomRows(stored.rows() - w).transpose() *
                y.bottomRows(stored.rows() - w);
        }
        const auto lower = stored.topRows(w).triangularView<Eigen::Lower>();
        const Eigen::MatrixXd back = lower.transpose().solve(
            Eigen::MatrixXd(y.middleRows(it->start, w)));
        y.middleRows(it->start, w) = back;
#endif
    }
    return y;
}

Eigen::VectorXd TiledCholeskyFactor::solve(const Eigen::VectorXd& y) const
{
    return solveColumns(y).col(0);
}

double TiledCholeskyFactor::logDeterminant() const
{
    if (!factored_)
        throw std::logic_error("tiled factor has no log determinant");
    return log_determinant_;
}

double TiledCholeskyFactor::inverseQuadratic(const Eigen::VectorXd& y) const
{
    return y.dot(solve(y));
}

Eigen::VectorXd TiledCholeskyFactor::quadraticDiagonal(
    const EigenMatrix& B) const
{
    const Eigen::MatrixXd solved = solveColumns(B);
    return (B.array() * solved.array()).colwise().sum().transpose();
}

}  // namespace gpr::linalg::linop
