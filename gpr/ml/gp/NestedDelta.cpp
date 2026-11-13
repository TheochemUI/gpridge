// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "NestedDelta.h"

#include <Eigen/Cholesky>

#include "../GaussianProcessRegression.h"
#include "../PermutationUtils.h"
#include <algorithm>
#include <cmath>
#include <limits>

#include "../../linalg/CholeskyUpdate.h"

#if !defined(EIGEN_USE_LAPACKE)
extern "C" {
void dpbtrf_(const char* uplo, const int* n, const int* kd, double* ab,
             const int* ldab, int* info);
void dpbtrs_(const char* uplo, const int* n, const int* kd, const int* nrhs,
             const double* ab, const int* ldab, double* b, const int* ldb,
             int* info);
}
#endif

namespace {

void factorBandLower(int n, int kd, double* ab, int ldab, int& info)
{
    char uplo = 'L';
#if defined(EIGEN_USE_LAPACKE)
    lapack_int length = n;
    lapack_int bandwidth = kd;
    lapack_int leading = ldab;
    lapack_int status = 0;
    dpbtrf_(&uplo, &length, &bandwidth, ab, &leading, &status);
    info = static_cast<int>(status);
#else
    dpbtrf_(&uplo, &n, &kd, ab, &ldab, &info);
#endif
}

void solveBandLower(int n, int kd, const double* ab, int ldab, double* rhs,
                    int& info)
{
    char uplo = 'L';
    const int nrhs = 1;
#if defined(EIGEN_USE_LAPACKE)
    lapack_int length = n;
    lapack_int bandwidth = kd;
    lapack_int equations = nrhs;
    lapack_int leading = ldab;
    lapack_int right_leading = n;
    lapack_int status = 0;
    dpbtrs_(&uplo, &length, &bandwidth, &equations, ab, &leading, rhs,
            &right_leading, &status);
    info = static_cast<int>(status);
#else
    dpbtrs_(&uplo, &n, &kd, &nrhs, ab, &ldab, rhs, &n, &info);
#endif
}

}  // namespace

namespace gpr::nested {
namespace {

double columnResidual(const Eigen::MatrixXd& lower,
                      const Eigen::MatrixXd& covariance, Eigen::Index column)
{
    const Eigen::VectorXd got =
        lower.triangularView<Eigen::Lower>() * lower.row(column).transpose();
    const double scale = 1.0 + covariance.col(column).norm();
    return (got - covariance.col(column)).norm() / scale;
}

bool packBand(const Eigen::MatrixXd& matrix, int kd, Eigen::MatrixXd& band)
{
    const int n = static_cast<int>(matrix.rows());
    if (kd < 0 || n <= 0 || matrix.cols() != n) return false;
    const int ldab = kd + 1;
    band = Eigen::MatrixXd::Zero(ldab, n);
    for (int col = 0; col < n; ++col) {
        const int last = std::min(n - 1, col + kd);
        for (int row = col; row <= last; ++row)
            band(row - col, col) = matrix(row, col);
    }
    return true;
}

bool expandBandFactor(const Eigen::MatrixXd& band, int kd, Eigen::MatrixXd& lower)
{
    const int n = static_cast<int>(band.cols());
    if (kd < 0 || band.rows() != kd + 1) return false;
    lower = Eigen::MatrixXd::Zero(n, n);
    for (int col = 0; col < n; ++col) {
        const int last = std::min(n - 1, col + kd);
        for (int row = col; row <= last; ++row) {
            const double value = band(row - col, col);
            if (!std::isfinite(value)) return false;
            lower(row, col) = value;
        }
        if (!(lower(col, col) > 0.0)) return false;
    }
    return true;
}

Eigen::VectorXd bandedSolve(const Eigen::MatrixXd& band, int kd,
                            const Eigen::VectorXd& rhs, bool* ok)
{
    const int n = static_cast<int>(rhs.size());
    const int ldab = kd + 1;
    int info = 0;
    Eigen::VectorXd solution = rhs;
    solveBandLower(n, kd, band.data(), ldab, solution.data(), info);
    if (ok != nullptr) *ok = info == 0 && solution.allFinite();
    return solution;
}

}  // namespace

std::vector<char> imagesMoved(const Eigen::MatrixXd& before,
                              const Eigen::MatrixXd& after, double threshold)
{
    const Eigen::Index count = std::min(before.rows(), after.rows());
    std::vector<char> moved(static_cast<std::size_t>(count), 1);
    if (before.cols() != after.cols() || !(threshold >= 0.0)) return moved;
    for (Eigen::Index row = 0; row < count; ++row) {
        const double step = (before.row(row) - after.row(row)).norm();
        moved[static_cast<std::size_t>(row)] =
            std::isfinite(step) && step > threshold ? 1 : 0;
    }
    return moved;
}

double blockBandMass(const Eigen::MatrixXd& matrix, int channels, int bandwidth)
{
    const Eigen::Index n = matrix.rows();
    if (channels <= 0 || bandwidth < 0 || n <= 0 || matrix.cols() != n ||
        n % channels != 0)
        return 0.0;
    long double inside = 0.0L;
    long double total = 0.0L;
    for (Eigen::Index col = 0; col < n; ++col) {
        const int image_col = static_cast<int>(col / channels);
        for (Eigen::Index row = 0; row < n; ++row) {
            const double value = matrix(row, col);
            const long double weight =
                static_cast<long double>(value) * static_cast<long double>(value);
            total += weight;
            const int image_row = static_cast<int>(row / channels);
            if (std::abs(image_row - image_col) <= bandwidth) inside += weight;
        }
    }
    if (!(total > 0.0L)) return 0.0;
    return static_cast<double>(inside / total);
}

bool rankOneDowndateLower(Eigen::MatrixXd& lower, const Eigen::VectorXd& vector)
{
    const Eigen::Index n = lower.rows();
    if (n <= 0 || lower.cols() != n || vector.size() != n ||
        !vector.allFinite())
        return false;
    if (vector.isZero(0.0)) return true;
    Eigen::VectorXd update = vector;
    for (Eigen::Index j = 0; j < n; ++j) {
        const double diagonal = lower(j, j);
        const double pivot = diagonal * diagonal - update(j) * update(j);
        if (!(diagonal > 0.0) || !(pivot > 0.0)) return false;
        const double radius = std::sqrt(pivot);
        const double cosine = diagonal / radius;
        const double sine = update(j) / radius;
        lower(j, j) = radius;
        for (Eigen::Index i = j + 1; i < n; ++i) {
            const double value = lower(i, j);
            const double tail = update(i);
            lower(i, j) = cosine * value - sine * tail;
            update(i) = -sine * value + cosine * tail;
        }
    }
    return true;
}

bool applyMovedColumns(Eigen::MatrixXd& lower, const Eigen::MatrixXd& columns,
                      const std::vector<int>& moved_rows)
{
    const Eigen::Index n = lower.rows();
    const int rank = static_cast<int>(columns.cols());
    if (rank <= 0 || columns.rows() != n || !columns.allFinite()) return false;
    if (columns.cwiseAbs().maxCoeff() == 0.0) return true;
    Eigen::MatrixXd block(rank, rank);
    for (int col = 0; col < rank; ++col) {
        for (int other = 0; other < rank; ++other)
            block(other, col) =
                columns(moved_rows[static_cast<std::size_t>(other)], col);
    }
    block = 0.5 * (block + block.transpose());
    Eigen::MatrixXd basis(n, 2 * rank);
    basis.leftCols(rank) = columns;
    basis.rightCols(rank).setZero();
    for (int index = 0; index < rank; ++index)
        basis(moved_rows[static_cast<std::size_t>(index)], rank + index) = 1.0;
    Eigen::MatrixXd middle = Eigen::MatrixXd::Zero(2 * rank, 2 * rank);
    middle.topRightCorner(rank, rank).setIdentity();
    middle.bottomLeftCorner(rank, rank).setIdentity();
    middle.bottomRightCorner(rank, rank) = -block;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(middle);
    if (spectrum.info() != Eigen::Success) return false;
    const Eigen::MatrixXd directions = basis * spectrum.eigenvectors();
    std::vector<int> order(static_cast<std::size_t>(2 * rank));
    for (int index = 0; index < 2 * rank; ++index)
        order[static_cast<std::size_t>(index)] = index;
    const Eigen::VectorXd& weights = spectrum.eigenvalues();
    std::sort(order.begin(), order.end(), [&](int left, int right) {
        return weights(left) > weights(right);
    });
    const double scale = std::max(1.0, columns.cwiseAbs().maxCoeff());
    Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic> factor =
        lower.cast<long double>();
    for (const int index: order) {
        const long double weight = static_cast<long double>(weights(index));
        if (std::abs(weight) <= 1e-24L * static_cast<long double>(scale))
            continue;
        Eigen::Matrix<long double, Eigen::Dynamic, 1> update =
            directions.col(index).cast<long double>() * std::sqrt(std::abs(weight));
        const Eigen::Index width = factor.rows();
        const bool downdate = weight < 0.0L;
        bool ok = true;
        for (Eigen::Index j = 0; j < width && ok; ++j) {
            const long double diagonal = factor(j, j);
            long double radius = 0.0L;
            long double cosine = 0.0L;
            long double sine = 0.0L;
            if (!downdate) {
                radius = std::hypot(diagonal, update(j));
                if (!(diagonal > 0.0L) || !std::isfinite(static_cast<double>(radius)))
                    ok = false;
                else {
                    cosine = diagonal / radius;
                    sine = update(j) / radius;
                }
            } else {
                const long double pivot =
                    diagonal * diagonal - update(j) * update(j);
                if (!(diagonal > 0.0L) || !(pivot > 0.0L)) ok = false;
                else {
                    radius = std::sqrt(pivot);
                    cosine = diagonal / radius;
                    sine = update(j) / radius;
                }
            }
            if (!ok) break;
            factor(j, j) = radius;
            for (Eigen::Index i = j + 1; i < width; ++i) {
                const long double value = factor(i, j);
                const long double tail = update(i);
                if (!downdate) {
                    factor(i, j) = cosine * value + sine * tail;
                    update(i) = -sine * value + cosine * tail;
                } else {
                    factor(i, j) = cosine * value - sine * tail;
                    update(i) = -sine * value + cosine * tail;
                }
            }
        }
        if (!ok) return false;
        lower = factor.cast<double>();
    }
    return true;
}

Eigen::VectorXd factorColumn(const Eigen::MatrixXd& lower, Eigen::Index column)
{
    return lower.triangularView<Eigen::Lower>() * lower.row(column).transpose();
}

bool differenceUpdateLower(Eigen::MatrixXd& lower, const Eigen::MatrixXd& K_old,
                           const Eigen::MatrixXd& K_new,
                           const std::vector<int>& moved_rows)
{
    const Eigen::Index n = lower.rows();
    const int rank = static_cast<int>(moved_rows.size());
    if (rank <= 0 || n <= 0 || lower.cols() != n || K_old.rows() != n ||
        K_old.cols() != n || K_new.rows() != n || K_new.cols() != n ||
        rank >= n)
        return false;
    for (const int row: moved_rows)
        if (row < 0 || row >= n) return false;
    Eigen::MatrixXd trial = lower;
    const double scale =
        std::max(1.0, K_new.cwiseAbs().maxCoeff());
    for (int pass = 0; pass < 4; ++pass) {
        Eigen::MatrixXd columns(n, rank);
        double largest = 0.0;
        for (int index = 0; index < rank; ++index) {
            const int row = moved_rows[static_cast<std::size_t>(index)];
            const Eigen::VectorXd current =
                pass == 0 ? K_old.col(row) : factorColumn(trial, row);
            columns.col(index) = K_new.col(row) - current;
            largest = std::max(largest, columns.col(index).cwiseAbs().maxCoeff());
        }
        if (largest <= 1e-12 * scale) {
            lower = std::move(trial);
            return true;
        }
        if (!applyMovedColumns(trial, columns, moved_rows)) return false;
    }
    double largest = 0.0;
    for (const int row: moved_rows)
        largest = std::max(
            largest, (K_new.col(row) - factorColumn(trial, row)).cwiseAbs().maxCoeff());
    if (largest > 1e-12 * scale) return false;
    lower = std::move(trial);
    return true;
}

double factorColumnResidual(const Eigen::MatrixXd& lower,
                            const Eigen::MatrixXd& covariance)
{
    const Eigen::Index n = lower.rows();
    if (n <= 0 || lower.cols() != n || covariance.rows() != n ||
        covariance.cols() != n)
        return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    const Eigen::Index stride = std::max<Eigen::Index>(1, n / 8);
    for (Eigen::Index column = 0; column < n; column += stride)
        worst = std::max(worst, columnResidual(lower, covariance, column));
    worst = std::max(worst, columnResidual(lower, covariance, n - 1));
    for (Eigen::Index row = 0; row < n; ++row) {
        const double diagonal = lower.row(row).squaredNorm();
        const double scale = 1.0 + std::abs(covariance(row, row));
        worst = std::max(worst, std::abs(diagonal - covariance(row, row)) / scale);
    }
    return worst;
}

Eigen::MatrixXd perturbCovariance(
    const Eigen::MatrixXd& covariance,
    const std::vector<Eigen::MatrixXd>& derivative_blocks,
    const Eigen::VectorXd& dtheta)
{
    Eigen::MatrixXd perturbed = covariance;
    if (dtheta.size() != static_cast<Eigen::Index>(derivative_blocks.size()))
        return Eigen::MatrixXd();
    for (Eigen::Index parameter = 0; parameter < dtheta.size(); ++parameter) {
        const Eigen::MatrixXd& block = derivative_blocks[static_cast<std::size_t>(
            parameter)];
        if (block.rows() != covariance.rows() || block.cols() != covariance.cols())
            return Eigen::MatrixXd();
        perturbed.noalias() += dtheta(parameter) * block;
    }
    return perturbed;
}

IterativeSolve solveDrift(const Eigen::MatrixXd& K_new,
                          const Eigen::MatrixXd& L_old,
                          const Eigen::VectorXd& b, double rtol)
{
    IterativeSolve result;
    const Eigen::Index n = b.size();
    if (n <= 0 || K_new.rows() != n || K_new.cols() != n || L_old.rows() != n ||
        L_old.cols() != n || !b.allFinite() || !(rtol > 0.0))
        return result;
    const double b_norm = b.stableNorm();
    auto apply = [&](const Eigen::VectorXd& residual) {
        const Eigen::VectorXd forward =
            L_old.triangularView<Eigen::Lower>().solve(residual);
        return Eigen::VectorXd(
            L_old.triangularView<Eigen::Lower>().transpose().solve(forward));
    };
    result.x = apply(b);
    const double tolerance = rtol * (b_norm > 0.0 ? b_norm : 1.0);
    const int iteration_limit = std::max(8, static_cast<int>(2 * n));
    for (int iteration = 1; iteration <= iteration_limit; ++iteration) {
        const Eigen::VectorXd residual = b - K_new * result.x;
        result.residual = residual.stableNorm();
        result.iterations = iteration;
        if (std::isfinite(result.residual) && result.residual <= tolerance) {
            result.converged = true;
            return result;
        }
        result.x += apply(residual);
    }
    const Eigen::VectorXd residual = b - K_new * result.x;
    result.residual = residual.stableNorm();
    result.converged =
        std::isfinite(result.residual) && result.residual <= tolerance;
    return result;
}

int negligibleBandwidth(const Eigen::MatrixXd& matrix, int channels,
                        int max_bandwidth, double mass_limit)
{
    if (!(mass_limit >= 0.0) || channels <= 0) return -1;
    const int images = static_cast<int>(matrix.rows() / channels);
    const int limit = std::min(max_bandwidth, std::max(0, images - 1));
    for (int bandwidth = 0; bandwidth <= limit; ++bandwidth) {
        const double inside = blockBandMass(matrix, channels, bandwidth);
        if (1.0 - inside <= mass_limit) return bandwidth;
    }
    return -1;
}

BandedSolve solveBandedCorrected(const Eigen::MatrixXd& matrix,
                                 const Eigen::VectorXd& rhs, int channels,
                                 int bandwidth, double rtol)
{
    BandedSolve result;
    const int n = static_cast<int>(matrix.rows());
    if (channels <= 0 || bandwidth < 0 || n <= 0 || matrix.cols() != n ||
        rhs.size() != n || n % channels != 0 || !(rtol > 0.0))
        return result;
    const int kd = std::min(n - 1, (bandwidth + 1) * channels - 1);
    Eigen::MatrixXd band;
    if (!packBand(matrix, kd, band)) return result;
    int info = 0;
    const int ldab = kd + 1;
    factorBandLower(n, kd, band.data(), ldab, info);
    if (info != 0 || !expandBandFactor(band, kd, result.lower)) return result;
    result.bandwidth = bandwidth;
    bool solved = false;
    result.x = bandedSolve(band, kd, rhs, &solved);
    if (!solved) return result;
    const double rhs_norm = rhs.stableNorm();
    const double tolerance = rtol * (rhs_norm > 0.0 ? rhs_norm : 1.0);
    for (int iteration = 0; iteration < 32; ++iteration) {
        const Eigen::VectorXd residual = rhs - matrix * result.x;
        result.residual = residual.stableNorm();
        result.iterations = iteration;
        if (std::isfinite(result.residual) && result.residual <= tolerance) {
            result.converged = true;
            return result;
        }
        const Eigen::VectorXd step = bandedSolve(band, kd, residual, &solved);
        if (!solved) return result;
        result.x += step;
    }
    result.residual = (rhs - matrix * result.x).stableNorm();
    result.converged =
        std::isfinite(result.residual) && result.residual <= tolerance;
    result.iterations = 32;
    return result;
}

double arcBandMass(const Eigen::MatrixXd& matrix,
                   const Eigen::MatrixXd& positions, int channels,
                   int bandwidth)
{
    const Eigen::Index n = matrix.rows();
    if (channels <= 0 || bandwidth < 0 || n <= 0 || n % channels != 0 ||
        positions.rows() != n / channels || positions.cols() <= 0)
        return 0.0;
    const Eigen::Index images = positions.rows();
    Eigen::VectorXd coordinate = positions.rowwise().mean();
    if (positions.cols() > 1) {
        const Eigen::VectorXd center = positions.colwise().mean();
        Eigen::MatrixXd centered = positions.rowwise() - center.transpose();
        Eigen::VectorXd axis = centered.col(0);
        if (axis.norm() == 0.0) axis = Eigen::VectorXd::Ones(images);
        for (int sweep = 0; sweep < 4; ++sweep) {
            axis = centered.transpose() * (centered * axis);
            const double norm = axis.norm();
            if (!(norm > 0.0)) break;
            axis /= norm;
        }
        coordinate = centered * axis;
    }
    std::vector<Eigen::Index> order(static_cast<std::size_t>(images));
    for (Eigen::Index image = 0; image < images; ++image)
        order[static_cast<std::size_t>(image)] = image;
    std::sort(order.begin(), order.end(), [&](Eigen::Index left, Eigen::Index right) {
        return coordinate(left) < coordinate(right);
    });
    std::vector<int> place(static_cast<std::size_t>(images));
    for (Eigen::Index rank = 0; rank < images; ++rank)
        place[static_cast<std::size_t>(order[static_cast<std::size_t>(rank)])] =
            static_cast<int>(rank);
    long double inside = 0.0L;
    long double total = 0.0L;
    for (Eigen::Index col = 0; col < n; ++col) {
        const int image_col = place[static_cast<std::size_t>(col / channels)];
        for (Eigen::Index row = 0; row < n; ++row) {
            const long double weight = static_cast<long double>(matrix(row, col)) *
                                       static_cast<long double>(matrix(row, col));
            total += weight;
            const int image_row = place[static_cast<std::size_t>(row / channels)];
            if (std::abs(image_row - image_col) <= bandwidth) inside += weight;
        }
    }
    if (!(total > 0.0L)) return 0.0;
    return static_cast<double>(inside / total);
}

}  // namespace gpr::nested

namespace gpr {
namespace {

bool samePosition(const Eigen::VectorXd& left, const Eigen::MatrixXd& right,
                  Eigen::Index row)
{
    if (left.size() != right.cols()) return false;
    for (Eigen::Index col = 0; col < left.size(); ++col)
        if (left(col) != right(row, col)) return false;
    return true;
}

}  // namespace

void GaussianProcessRegression::nestedCommitTiles(
    const Eigen::VectorXd& theta, const Eigen::MatrixXd& features,
    const Eigen::MatrixXd& gram)
{
    nested_tile_cache_.valid = gram.size() > 0 && features.rows() > 0;
    nested_tile_cache_.theta = theta;
    nested_tile_cache_.features = features;
    nested_tile_cache_.gram = gram;
}

bool GaussianProcessRegression::adoptBandPosteriorForDimer() noexcept
{
    if (L.rows() <= 0 || L.cols() != L.rows() || a.size() != L.rows())
        return false;
    ++nested_band_adoptions_;
    return true;
}

GaussianProcessRegression::NestedBandMass
GaussianProcessRegression::nestedBandMass() const
{
    NestedBandMass report;
    if (C.rows() <= 0 || C.cols() != C.rows()) return report;
    const int channels =
        R_indices.size() == C.rows()
            ? static_cast<int>(detail::storedObservationChannelCount(R_indices))
            : 0;
    if (channels <= 0 || C.rows() % channels != 0) return report;
    report.channels = channels;
    report.observations = static_cast<int>(C.rows() / channels);
    report.stored_k0 = nested::blockBandMass(C, channels, 0);
    report.stored_k1 = nested::blockBandMass(C, channels, 1);
    report.stored_k2 = nested::blockBandMass(C, channels, 2);
    if (L.rows() == C.rows())
        report.factor_k1 = nested::blockBandMass(L, channels, 1);
    if (R_matrix.rows() >= report.observations && R_matrix.cols() > 0) {
        const Eigen::MatrixXd positions =
            R_matrix.topRows(report.observations);
        report.arc_k1 =
            nested::arcBandMass(C, positions, channels, 1);
    }
    return report;
}

bool GaussianProcessRegression::nestedRecallPredictions(
    const Observation& query, std::vector<char>& hits, Observation& recalled,
    bool variance) const
{
    hits.assign(static_cast<std::size_t>(query.R.rows()), 0);
    if (!nested_delta_enabled_ || query.R.rows() <= 0) return false;
    if (variance) {
        if (nested_variance_stamp_ != nested_factor_stamp_) return false;
    } else if (nested_predict_alpha_.size() != a.size() ||
               !(nested_predict_alpha_.array() == a.array()).all()) {
        return false;
    }
    const auto& slots = variance ? nested_variance_slots_ : nested_predict_slots_;
    recalled.E = Eigen::RowVectorXd::Zero(query.R.rows());
    recalled.G = Eigen::MatrixXd::Zero(query.R.rows(), query.R.cols());
    for (Eigen::Index row = 0; row < query.R.rows(); ++row) {
        for (const auto& slot: slots) {
            if (!samePosition(slot.position, query.R, row) ||
                slot.gradient.size() != query.R.cols())
                continue;
            hits[static_cast<std::size_t>(row)] = 1;
            recalled.E(0, row) = slot.energy;
            recalled.G.row(row) = slot.gradient.transpose();
            break;
        }
    }
    return true;
}

void GaussianProcessRegression::nestedStorePredictions(const Observation& query,
                                                       bool variance)
{
    if (!nested_delta_enabled_ || query.R.rows() <= 0 || query.E.cols() < query.R.rows() ||
        query.G.rows() < query.R.rows())
        return;
    auto& slots = variance ? nested_variance_slots_ : nested_predict_slots_;
    if (!variance) nested_predict_alpha_ = a;
    if (variance) nested_variance_stamp_ = nested_factor_stamp_;
    for (Eigen::Index row = 0; row < query.R.rows(); ++row) {
        NestedQuerySlot* slot = nullptr;
        for (auto& existing: slots) {
            if (samePosition(existing.position, query.R, row)) {
                slot = &existing;
                break;
            }
        }
        if (slot == nullptr) {
            slots.push_back(NestedQuerySlot{});
            slot = &slots.back();
            slot->position = query.R.row(row).transpose();
        }
        slot->energy = query.E(0, row);
        slot->gradient = query.G.row(row).transpose();
    }
}

}  // namespace gpr
