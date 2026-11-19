// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "KokkosMolecularPosterior.h"

#include <Kokkos_Sort.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

#include "../../backend/DistributionFunctions.h"
#include "../../structures/Structures.h"
#include "KokkosCalibration.h"
#include "KokkosDensePosterior.h"
#include "KokkosDeviceOps.h"
#include "KokkosJointKernel.h"
#include "KokkosTransferBudget.h"
#include "TeamFactor.h"

namespace gpr::linalg {
namespace {
using Exec = detail::exec_space;
using V = kokkos_joint::Views<Exec>;
using Rows = kokkos_joint::JointRows<Exec>;
using Posterior = detail::KokkosDensePosterior<Exec>;
using Spatial = Kokkos::View<double***, Kokkos::LayoutLeft, V::memory_space>;

// Serial factorization. An OpenMP triangular solve changes the
// leave-one-out scores with the thread count; this loop does not.
bool extended_precision_loo(const double* kernel, int stride,
                            const double* targets, const double* noise,
                            double jitter, int n, double variance_scale,
                            double quantile, double out[7])
{
    if (n < 1 || stride < n || kernel == nullptr || targets == nullptr ||
        noise == nullptr)
        return false;
    std::vector<double> factor(static_cast<std::size_t>(n) *
                               static_cast<std::size_t>(n));
    std::vector<double> coefficients(static_cast<std::size_t>(n));
    const auto at = [&](int row, int column) -> double& {
        return factor[static_cast<std::size_t>(row) +
                      static_cast<std::size_t>(n) *
                          static_cast<std::size_t>(column)];
    };
    for (int column = 0; column < n; ++column) {
        coefficients[static_cast<std::size_t>(column)] = targets[column];
        for (int row = 0; row < n; ++row) {
            double value =
                kernel[row + static_cast<std::size_t>(stride) * column];
            if (row == column) value += noise[row] + jitter;
            at(row, column) = value;
        }
    }
    for (int column = 0; column < n; ++column) {
        double diagonal = at(column, column);
        for (int k = 0; k < column; ++k)
            diagonal -= at(column, k) * at(column, k);
        if (!(diagonal > 0.0)) return false;
        at(column, column) = std::sqrt(diagonal);
        for (int row = column + 1; row < n; ++row) {
            double dot = at(row, column);
            for (int k = 0; k < column; ++k)
                dot -= at(row, k) * at(column, k);
            at(row, column) = dot / at(column, column);
        }
    }
    for (int row = 0; row < n; ++row) {
        double sum = coefficients[static_cast<std::size_t>(row)];
        for (int k = 0; k < row; ++k)
            sum -= at(row, k) * coefficients[static_cast<std::size_t>(k)];
        coefficients[static_cast<std::size_t>(row)] = sum / at(row, row);
    }
    for (int row = n - 1; row >= 0; --row) {
        double sum = coefficients[static_cast<std::size_t>(row)];
        for (int k = row + 1; k < n; ++k)
            sum -= at(k, row) * coefficients[static_cast<std::size_t>(k)];
        coefficients[static_cast<std::size_t>(row)] = sum / at(row, row);
    }
    std::vector<double> column_values(static_cast<std::size_t>(n));
    std::vector<double> precision(static_cast<std::size_t>(n));
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < n; ++row) {
            double sum = row == column ? 1.0 : 0.0;
            for (int k = 0; k < row; ++k)
                sum -= at(row, k) * column_values[static_cast<std::size_t>(k)];
            column_values[static_cast<std::size_t>(row)] = sum / at(row, row);
        }
        double norm = 0.0;
        for (int row = 0; row < n; ++row)
            norm += column_values[static_cast<std::size_t>(row)] *
                    column_values[static_cast<std::size_t>(row)];
        if (!(norm > 0.0)) return false;
        precision[static_cast<std::size_t>(column)] = norm;
    }
    double sum = 0.0, sumsq = 0.0, sum_lpd = 0.0;
    int covered = 0;
    const double pi = std::acos(-1.0);
    for (int i = 0; i < n; ++i) {
        const double weight = coefficients[static_cast<std::size_t>(i)];
        const double qi = precision[static_cast<std::size_t>(i)];
        const double z = weight / std::sqrt(qi);
        const double physical = variance_scale / qi;
        const double density = -0.5 * (std::log(2.0 * pi * physical) + z * z);
        if (!std::isfinite(z) || !std::isfinite(density)) return false;
        sum += z;
        sumsq += z * z;
        sum_lpd += density;
        if (std::abs(static_cast<double>(z)) <= quantile) ++covered;
    }
    const double count = static_cast<double>(n);
    const double rms = std::sqrt(sumsq / count);
    int calibrated = 0;
    for (int i = 0; i < n; ++i) {
        const double z = coefficients[static_cast<std::size_t>(i)] /
                         std::sqrt(precision[static_cast<std::size_t>(i)]);
        if (std::abs(z) <= quantile * rms) ++calibrated;
    }
    out[0] = count;
    out[1] = static_cast<double>(covered) / count;
    out[2] = static_cast<double>(calibrated) / count;
    out[3] = rms;
    out[4] = sum / count;
    out[5] = rms;
    out[6] = sum_lpd / count;
    return true;
}

struct Cell {
    int rank = 0;
    double basis[3][3]{}, dual[3][3]{}, dual_norm[3]{};

    explicit Cell(const double* cell)
    {
        Eigen::Matrix<double, 3, Eigen::Dynamic> matrix(3, 0);
        for (int row = 0; row < 3; ++row) {
            Eigen::Vector3d vector(cell[3 * row], cell[3 * row + 1],
                                   cell[3 * row + 2]);
            if (!vector.allFinite())
                throw std::invalid_argument("cell must be finite");
            if (vector.squaredNorm() == 0.0) continue;
            matrix.conservativeResize(3, rank + 1);
            matrix.col(rank++) = vector;
        }
        if (!rank) return;
        const auto gram = (matrix.transpose() * matrix).eval();
        Eigen::LDLT<Eigen::MatrixXd> factor(gram);
        if (factor.info() != Eigen::Success || !factor.isPositive())
            throw std::invalid_argument(
                "periodic basis must have independent vectors");
        const Eigen::MatrixXd inverse = factor.solve(matrix.transpose());
        if (!inverse.allFinite() ||
            !(inverse * matrix)
                 .isApprox(Eigen::MatrixXd::Identity(rank, rank), 1e-10))
            throw std::invalid_argument(
                "periodic dual is numerically singular");
        for (int r = 0; r < rank; ++r) {
            dual_norm[r] = inverse.row(r).norm();
            for (int d = 0; d < 3; ++d) {
                basis[r][d] = matrix(d, r);
                dual[r][d] = inverse(r, d);
            }
        }
    }

    // The dual bounds every lattice coefficient of a shorter displacement,
    // including cells whose closest image lies outside the adjacent 27 cells.
    KOKKOS_INLINE_FUNCTION bool wrap(double* displacement) const
    {
        if (!rank) return true;
        double fractional[3]{},
            best[3]{displacement[0], displacement[1], displacement[2]};
        for (int r = 0; r < rank; ++r) {
            for (int d = 0; d < 3; ++d)
                fractional[r] += dual[r][d] * displacement[d];
            const double shift = Kokkos::floor(fractional[r] + 0.5);
            for (int d = 0; d < 3; ++d)
                best[d] -= shift * basis[r][d];
        }
        double best2 =
            best[0] * best[0] + best[1] * best[1] + best[2] * best[2];
        const double radius = Kokkos::sqrt(best2);
        long long lo[3]{}, hi[3]{};
        for (int r = 0; r < rank; ++r) {
            const double bound = radius * dual_norm[r];
            const double pad = 32 * std::numeric_limits<double>::epsilon() *
                               (1 + Kokkos::abs(fractional[r]) + bound);
            const double a = Kokkos::ceil(fractional[r] - bound - pad);
            const double b = Kokkos::floor(fractional[r] + bound + pad);
            if (!Kokkos::isfinite(a) || !Kokkos::isfinite(b) || a < -9e18 ||
                b > 9e18)
                return false;
            lo[r] = static_cast<long long>(a);
            hi[r] = static_cast<long long>(b);
        }
        for (long long i = lo[0]; i <= hi[0]; ++i)
            for (long long j = lo[1]; j <= hi[1]; ++j)
                for (long long k = lo[2]; k <= hi[2]; ++k) {
                    const long long shifts[3]{i, j, k};
                    double candidate[3]{displacement[0], displacement[1],
                                        displacement[2]};
                    for (int r = 0; r < rank; ++r)
                        for (int d = 0; d < 3; ++d)
                            candidate[d] -= shifts[r] * basis[r][d];
                    const double norm2 = candidate[0] * candidate[0] +
                                         candidate[1] * candidate[1] +
                                         candidate[2] * candidate[2];
                    if (norm2 < best2) {
                        best2 = norm2;
                        for (int d = 0; d < 3; ++d)
                            best[d] = candidate[d];
                    }
                }
        for (int d = 0; d < 3; ++d)
            displacement[d] = best[d];
        return true;
    }
};

struct Pair {
    int first = 0, second = 0, type = 0;
    bool linear = false;
    double centre[3]{}, slope[3]{};
};
struct DescriptorKernel {
    V::matrix xyz, q;
    Spatial spatial;
    Kokkos::View<Pair*, V::memory_space> vocabulary;
    V::matrix fixed;
    Cell periodic;
    int nm;
    double R, shell;
    Kokkos::View<int, V::memory_space> invalid;
    KOKKOS_INLINE_FUNCTION void operator()(const int row, const int p) const
    {
        const auto pair = vocabulary(p);
        double dr[3];
        for (int d = 0; d < 3; ++d)
            dr[d] = xyz(row, 3 * pair.first + d) -
                    (pair.linear        ? pair.centre[d]
                     : pair.second < nm ? xyz(row, 3 * pair.second + d)
                                        : fixed(pair.second - nm, d));
        bool ok = periodic.wrap(dr);
        double r2 = 0;
        for (int d = 0; d < 3; ++d)
            r2 += dr[d] * dr[d];
        if ((!pair.linear && !(r2 > 0.0)) || !Kokkos::isfinite(r2) || !ok) {
            Kokkos::atomic_exchange(&invalid(), 1);
            q(row, p) = 0;
            for (int d = 0; d < 3; ++d)
                spatial(row, p, d) = 0;
            return;
        }
        if (pair.linear) {
            double value = 0;
            for (int d = 0; d < 3; ++d) {
                value += pair.slope[d] * dr[d];
                spatial(row, p, d) = pair.slope[d];
            }
            q(row, p) = value;
            return;
        }
        const double r = Kokkos::sqrt(r2), inverse = 1 / r;
        double value = inverse, slope = -inverse * inverse;
        if (R > 0 && r >= R) {
            value = 0;
            slope = 0;
        } else if (R > 0 && r > R - shell) {
            const double u = (R - r) / shell, v = 1 - u;
            const double sw =
                u * u * u * Kokkos::fma(v, Kokkos::fma(6.0, v, 3.0), 1.0);
            const double ds = -30 * u * u * v * v / shell;
            value = sw * inverse;
            slope = (ds - sw * inverse) * inverse;
        }
        q(row, p) = value;
        for (int d = 0; d < 3; ++d)
            spatial(row, p, d) = slope * dr[d] * inverse;
    }
};
struct DescriptorRows {
    V::matrix q;
    Spatial spatial;
    V::ivector channel, geometry;
    V::matrix coordinates;
    EigenMatrix witness;
    Eigen::VectorXd indices;
    Rows rows(const V::ivector& first, const V::ivector& second) const
    {
        return {q, {}, channel, geometry, first, second, spatial};
    }
};
bool sameVector(const Eigen::VectorXd& left, const Eigen::VectorXd& right)
{
    return left.size() == right.size() && (left.array() == right.array()).all();
}
bool identical(const EigenMatrix& a, const EigenMatrix& b)
{
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           (a.array() == b.array()).all();
}
}  // namespace

struct KokkosMolecularPosterior::Impl {
    Exec exec;
    AtomsConfiguration conf;
    Cell cell;
    double far_radius, cutoff, width, nugget = 0.0;
    int moving, types;
    Kokkos::View<Pair*, V::memory_space> pairs;
    V::ivector first, second, pair_type;
    V::matrix frozen, covariance, cross;
    V::vector targets, noise, lengths, prior;
    Eigen::VectorXd target_witness, noise_witness, length_witness;
    double configured_jitter = 0.0;
    DescriptorRows training, query;
    kokkos_joint::PairTypeIndex<Exec> pair_index;
    kokkos_joint::JointHyper<Exec> hyper;
    KokkosMolecularStats stats;
    detail::TransferCounters transfers;
    Posterior posterior;
    std::shared_ptr<const KokkosFactor> factor;
    bool predicted = false;
    double cached_nll_ = std::numeric_limits<double>::quiet_NaN();
    double calibration_ = 1.0;
    Kokkos::View<char*, V::memory_space> training_pack, query_pack, hyper_pack,
        append_pack;
    Kokkos::View<int, V::memory_space> descriptor_status;

    Impl(const AtomsConfiguration& configuration, double far)
        : conf(configuration),
          cell(configuration.cell),
          far_radius(far),
          cutoff(conf.pair_cutoff),
          width(conf.pair_cutoff_width),
          moving(conf.atoms_mov.type.size()),
          types(conf.n_pt),
          posterior(
              exec,
              [](const Exec& ex, const Posterior::matrix_type& view) {
                  KernelWall wall(KernelWall::Kind::Factor);
                  auto work = view;
                  return detail::kokkosFactorLower(ex, work);
              },
              [](const Exec& ex, const Posterior::matrix_type& L,
                 const Posterior::matrix_type& B, bool transpose) {
                  KernelWall wall(KernelWall::Kind::Solve);
                  auto work = B;
                  detail::solve_lower(ex, L, work, transpose);
              },
              &transfers)
    {
        if (!(far >= 0.0) || !std::isfinite(far) || !(cutoff >= 0.0) ||
            !std::isfinite(cutoff) || !(width >= 0.0) ||
            !std::isfinite(width) || (far > 0.0 && cutoff > 0.0) ||
            moving <= 0 || types < 0)
            throw std::invalid_argument(
                "invalid molecular descriptor configuration");
        if (cutoff > 0.0) {
            if (width == 0.0) width = std::min(1.0, .2 * cutoff);
            if (width >= cutoff)
                throw std::invalid_argument(
                    "cutoff shell must be smaller than its radius");
        }
        const int n_frozen = conf.atoms_froz_active.type.size();
        if (conf.atoms_froz_active.positions.size() != 3 * n_frozen ||
            !conf.atoms_froz_active.positions.allFinite())
            throw std::invalid_argument(
                "frozen coordinates have incompatible dimensions");
        EigenMatrix frozen_host(n_frozen, 3);
        for (int i = 0; i < n_frozen; ++i)
            for (int d = 0; d < 3; ++d)
                frozen_host(i, d) =
                    conf.atoms_froz_active.positions.data()[3 * i + d];
        frozen = V::matrix("gpr frozen positions", frozen_host.rows(),
                           frozen_host.cols());
        detail::audited_deep_copy(exec, frozen, detail::wrap(frozen_host),
                                  frozen_host.size() * sizeof(double),
                                  detail::CopyRole::ToExecution);
        stats.input_bytes += frozen_host.size() * sizeof(double);
        std::vector<Pair> vocabulary;
        for (int a = 0; a < moving; ++a) {
            std::vector<Eigen::Matrix3d> tensor(types, Eigen::Matrix3d::Zero());
            if (far > 0.0 && (conf.atoms_mov.positions.size() != 3 * moving ||
                              !conf.atoms_mov.positions.allFinite()))
                throw std::invalid_argument(
                    "far field requires finite reference positions");
            for (int b = a + 1; b < moving + n_frozen; ++b) {
                const int at = conf.atoms_mov.type(a);
                const int bt = b < moving
                                   ? conf.atoms_mov.type(b)
                                   : conf.atoms_froz_active.type(b - moving);
                if (at < 0 || bt < 0 || at >= conf.pairtype.rows() ||
                    bt >= conf.pairtype.cols())
                    throw std::invalid_argument(
                        "atom type is outside the pair vocabulary");
                const int type = conf.pairtype(at, bt);
                if (type < 0 || type >= types) continue;
                if (far > 0.0 && b >= moving) {
                    double dr[3];
                    for (int d = 0; d < 3; ++d)
                        dr[d] = conf.atoms_mov.positions.data()[3 * a + d] -
                                frozen_host(b - moving, d);
                    if (!cell.wrap(dr))
                        throw std::invalid_argument(
                            "far field periodic image overflow");
                    const Eigen::Vector3d r(dr[0], dr[1], dr[2]);
                    const double r2 = r.squaredNorm();
                    if (r2 >= far * far) {
                        tensor[type] += r * r.transpose() / (r2 * r2 * r2);
                        continue;
                    }
                }
                vocabulary.push_back(Pair{a, b, type});
            }
            for (int t = 0; t < types; ++t) {
                if (tensor[t].isZero(0.0)) continue;
                const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(
                    tensor[t]);
                if (eig.info() != Eigen::Success ||
                    eig.eigenvalues().minCoeff() <
                        -64 * std::numeric_limits<double>::epsilon() *
                            tensor[t].norm())
                    throw std::runtime_error(
                        "far field tensor is not positive semidefinite");
                for (int d = 0; d < 3; ++d) {
                    Pair p{a, moving + n_frozen + 3 * t + d, t, true};
                    const auto slope =
                        (std::sqrt(std::max(0.0, eig.eigenvalues()(d))) *
                         eig.eigenvectors().col(d))
                            .eval();
                    for (int c = 0; c < 3; ++c) {
                        p.centre[c] =
                            conf.atoms_mov.positions.data()[3 * a + c];
                        p.slope[c] = slope(c);
                    }
                    vocabulary.push_back(p);
                }
            }
        }
        pairs = decltype(pairs)("gpr pair vocabulary", vocabulary.size());
        auto ph = detail::audited_create_mirror_view(pairs);
        first = V::ivector("gpr pair first", vocabulary.size());
        second = V::ivector("gpr pair second", vocabulary.size());
        pair_type = V::ivector("gpr pair type", vocabulary.size());
        auto f = detail::audited_create_mirror_view(first),
             s = detail::audited_create_mirror_view(second),
             t = detail::audited_create_mirror_view(pair_type);
        for (std::size_t p = 0; p < vocabulary.size(); ++p) {
            ph(p) = vocabulary[p];
            f(p) = ph(p).first;
            s(p) = ph(p).second;
            t(p) = ph(p).type;
        }
        detail::audited_deep_copy(exec, pairs, ph,
                                  vocabulary.size() * sizeof(Pair),
                                  detail::CopyRole::ToExecution);
        detail::audited_deep_copy(exec, first, f,
                                  vocabulary.size() * sizeof(int),
                                  detail::CopyRole::ToExecution);
        detail::audited_deep_copy(exec, second, s,
                                  vocabulary.size() * sizeof(int),
                                  detail::CopyRole::ToExecution);
        detail::audited_deep_copy(exec, pair_type, t,
                                  vocabulary.size() * sizeof(int),
                                  detail::CopyRole::ToExecution);
        exec.fence("gpr upload fixed pair vocabulary");
        stats.input_bytes +=
            vocabulary.size() * (sizeof(Pair) + 3 * sizeof(int));
        pair_index =
            kokkos_joint::build_pair_type_index(exec, pair_type, types);
    }

    Kokkos::View<char*, V::memory_space> uploadBytes(
        const std::vector<char>& host, const char* label)
    {
        Kokkos::View<char*, V::memory_space> device(std::string(label),
                                                    host.size());
        if (!host.empty()) {
            Kokkos::View<const char*, Kokkos::HostSpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                raw(host.data(), host.size());
            detail::audited_deep_copy(exec, device, raw, host.size(),
                                      detail::CopyRole::ToExecution);
        }
        exec.fence("gpr resident pack");
        stats.input_bytes += host.size();
        return device;
    }

    static int countUnique(const EigenMatrix& input)
    {
        int unique = 0;
        for (Eigen::Index row = 0; row < input.rows(); ++row) {
            bool seen = false;
            for (Eigen::Index earlier = 0; earlier < row && !seen; ++earlier) {
                bool same = true;
                for (Eigen::Index c = 0; c < input.cols() && same; ++c)
                    same = input(row, c) == input(earlier, c);
                seen = same;
            }
            if (!seen) ++unique;
        }
        return unique;
    }

    static void validateRows(const EigenMatrix& input,
                             const Eigen::VectorXd& channels, int moving)
    {
        if (input.cols() < 3 * moving || channels.size() != input.rows() ||
            !input.allFinite())
            throw std::invalid_argument(
                "molecular observation rows have incompatible dimensions");
        for (Eigen::Index row = 0; row < channels.size(); ++row)
            if (!std::isfinite(channels(row)) || channels(row) < 0 ||
                channels(row) > 3 * moving ||
                std::floor(channels(row)) != channels(row))
                throw std::invalid_argument(
                    "invalid Cartesian observation channel");
    }

    std::vector<char> packRows(int kind, const EigenMatrix& rows,
                               const Eigen::VectorXd& channels,
                               const Eigen::VectorXd* targets,
                               const Eigen::VectorXd* noise,
                               const Eigen::VectorXd* lengths, double magnitude,
                               double constant, double nugget, double jitter,
                               const Eigen::VectorXd* direction,
                               double scale) const
    {
        int n = static_cast<int>(rows.rows());
        if (targets && targets->size() > n)
            n = static_cast<int>(targets->size());
        if (kind == 5 && direction) n = static_cast<int>(direction->size());
        if (kind == 7 && targets) n = static_cast<int>(targets->size());
        const int cols = static_cast<int>(rows.cols());
        const int ntypes = static_cast<int>(lengths ? lengths->size() : types);
        const auto layout = kokkosPackLayout(
            kind, kind == 5 ? static_cast<int>(direction->size()) : n,
            kind == 6 ? static_cast<int>(direction->size()) : cols, ntypes);
        std::vector<char> bytes(static_cast<std::size_t>(layout.nbytes), 0);
        std::memcpy(bytes.data(), &layout, sizeof(layout));
        const auto put = [&](int offset, const void* data, std::size_t size) {
            if (size) std::memcpy(bytes.data() + offset, data, size);
        };
        if (layout.off_rows && rows.size())
            put(layout.off_rows, rows.data(),
                static_cast<std::size_t>(rows.size()) * sizeof(double));
        if (layout.off_channels && channels.size()) {
            std::vector<int> encoded(static_cast<std::size_t>(channels.size()));
            for (Eigen::Index i = 0; i < channels.size(); ++i)
                encoded[static_cast<std::size_t>(i)] =
                    static_cast<int>(channels(i));
            put(layout.off_channels, encoded.data(),
                encoded.size() * sizeof(int));
        }
        if (layout.off_targets && targets)
            put(layout.off_targets, targets->data(),
                static_cast<std::size_t>(targets->size()) * sizeof(double));
        if (layout.off_noise && noise)
            put(layout.off_noise, noise->data(),
                static_cast<std::size_t>(noise->size()) * sizeof(double));
        if (layout.off_lengths && lengths) {
            Eigen::VectorXd inverse = lengths->array().square().inverse();
            put(layout.off_lengths, inverse.data(),
                static_cast<std::size_t>(inverse.size()) * sizeof(double));
        }
        if (layout.off_scalars && (kind == 1 || kind == 2 || kind == 6)) {
            const double scalars[4] = {magnitude, constant, nugget,
                                       kind == 6 ? scale : jitter};
            put(layout.off_scalars, scalars,
                (kind == 6 ? 1 : 4) * sizeof(double));
        }
        if (layout.off_direction && direction)
            put(layout.off_direction, direction->data(),
                static_cast<std::size_t>(direction->size()) * sizeof(double));
        if (kind == 6 && rows.size())
            put(layout.off_rows, rows.data(),
                static_cast<std::size_t>(rows.size()) * sizeof(double));
        return bytes;
    }

    bool describe(DescriptorRows& out, const V::matrix& raw,
                  const V::ivector& channels, int nunique,
                  const EigenMatrix& witness, const Eigen::VectorXd& indices)
    {
        if (identical(out.witness, witness) && sameVector(out.indices, indices))
            return false;
        const int n = static_cast<int>(raw.extent(0));
        const int cols = static_cast<int>(raw.extent(1));
        // Channel ids must outlive the upload they were packed in. The next
        // conditioning replaces that buffer, and an alias would then read
        // freed memory while the geometry itself is unchanged.
        out.channel = V::ivector("gpr observation channel", n);
        out.geometry = V::ivector("gpr observation geometry", n);
        out.coordinates = V::matrix("gpr compact coordinates", nunique, cols);
        const auto geometry = out.geometry;
        const auto compact = out.coordinates;
        const auto channel_out = out.channel;
        const auto channel_in = channels;
        Kokkos::parallel_for(
            "gpr compact geometries", Kokkos::RangePolicy<Exec>(exec, 0, 1),
            KOKKOS_LAMBDA(const int) {
                int next = 0;
                for (int row = 0; row < n; ++row) {
                    channel_out(row) = channel_in(row);
                    int id = -1;
                    for (int earlier = 0; earlier < next; ++earlier) {
                        bool same = true;
                        for (int c = 0; c < cols; ++c)
                            same = same && compact(earlier, c) == raw(row, c);
                        if (same) {
                            id = earlier;
                            break;
                        }
                    }
                    if (id < 0) {
                        id = next++;
                        for (int c = 0; c < cols; ++c)
                            compact(id, c) = raw(row, c);
                    }
                    geometry(row) = id;
                }
            });
        out.q = V::matrix("gpr inverse distances", nunique, pairs.extent(0));
        out.spatial =
            Spatial("gpr pair Cartesian slopes", nunique, pairs.extent(0), 3);
        descriptor_status =
            Kokkos::View<int, V::memory_space>("gpr descriptor status");
        const auto cleared = descriptor_status;
        Kokkos::parallel_for(
            "gpr clear descriptor status",
            Kokkos::RangePolicy<Exec>(exec, 0, 1),
            KOKKOS_LAMBDA(const int) { cleared() = 0; });
        const auto q = out.q;
        const auto spatial = out.spatial;
        const auto vocabulary = pairs;
        const auto fixed = frozen;
        const auto periodic = cell;
        const int nm = moving;
        const double R = cutoff, shell = width;
        const auto invalid = descriptor_status;
        Kokkos::parallel_for(
            "gpr molecular descriptors",
            Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>(
                exec, {0, 0},
                {static_cast<std::size_t>(nunique), pairs.extent(0)}),
            DescriptorKernel{compact, q, spatial, vocabulary, fixed, periodic,
                             nm, R, shell, invalid});
        exec.fence("gpr molecular descriptor validation");
        if constexpr (Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                                 V::memory_space>::accessible) {
            if (descriptor_status() != 0)
                throw std::invalid_argument(
                    "molecular descriptor has a coincident pair or invalid "
                    "periodic image");
        }
        out.witness = witness;
        out.indices = indices;
        ++stats.descriptor_builds;
        stats.descriptor_entries += 4 * q.size();
        return true;
    }

    V::vector aliasVector(const Kokkos::View<char*, V::memory_space>& pack,
                          int offset, int count) const
    {
        return V::vector(reinterpret_cast<double*>(pack.data() + offset),
                         count);
    }

    V::ivector aliasInts(const Kokkos::View<char*, V::memory_space>& pack,
                         int offset, int count) const
    {
        return V::ivector(reinterpret_cast<int*>(pack.data() + offset), count);
    }

    V::matrix aliasMatrix(const Kokkos::View<char*, V::memory_space>& pack,
                          int offset, int rows, int cols) const
    {
        return V::matrix(reinterpret_cast<double*>(pack.data() + offset), rows,
                         cols);
    }

    bool executionAccessible() const
    {
        return Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                          V::memory_space>::accessible;
    }

    void storeCalibration(double scale)
    {
        const auto stats_view = posterior.scalar_workspace();
        if (executionAccessible()) {
            stats_view(1) = scale;
            return;
        }
        Kokkos::parallel_for(
            "gpr store calibration", Kokkos::RangePolicy<Exec>(exec, 0, 1),
            KOKKOS_LAMBDA(const int) { stats_view(1) = scale; });
    }

    bool shortcutCertifiesUnitCalibration()
    {
        const auto alpha = posterior.alpha();
        const auto factor_view = posterior.factor();
        const int n = static_cast<int>(posterior.rows());
        exec.fence("gpr calibration shortcut");
        if (!executionAccessible()) {
            Kokkos::View<int, V::memory_space> flag("gpr calibration shortcut");
            Kokkos::parallel_for(
                "gpr calibration shortcut",
                Kokkos::RangePolicy<Exec>(exec, 0, 1),
                KOKKOS_LAMBDA(const int) {
                    const int stride = static_cast<int>(factor_view.stride(1));
                    const bool diagonal = kokkos_diagonal_certifies(
                        factor_view.data(), stride, alpha.data(), n);
                    const bool bounds =
                        !diagonal &&
                        kokkos_block_precision_certifies(
                            factor_view.data(), stride, alpha.data(), n);
                    flag() = diagonal || bounds ? 1 : 0;
                });
            int host = 0;
            Kokkos::View<int, Kokkos::HostSpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                raw(&host);
            detail::audited_deep_copy(exec, raw, flag, sizeof(int),
                                      detail::CopyRole::ToHost);
            exec.fence("gpr calibration shortcut");
            stats.output_bytes += sizeof(int);
            return host != 0;
        }
        const int stride = static_cast<int>(factor_view.stride(1));
        if (kokkos_diagonal_certifies(factor_view.data(), stride, alpha.data(),
                                      n))
            return true;
        return kokkos_block_precision_certifies(factor_view.data(), stride,
                                                alpha.data(), n);
    }

    void publishCalibration()
    {
        const int n = static_cast<int>(posterior.rows());
        const auto stats_view = posterior.scalar_workspace();
        if (n < 2 || shortcutCertifiesUnitCalibration()) {
            storeCalibration(1.0);
            return;
        }
        const auto q = posterior.inverse_diagonal();
        const auto alpha = posterior.alpha();
        const auto factor_view = posterior.factor();
        V::vector z2("gpr loo squared scores", n);
        Kokkos::View<int, V::memory_space> below("gpr loo unity count");
        Kokkos::View<int, V::memory_space> bad("gpr loo bad score");
        Kokkos::parallel_for(
            "gpr loo scores", Kokkos::RangePolicy<Exec>(exec, 0, 1),
            KOKKOS_LAMBDA(const int) {
                constexpr double kChi = 0.4549364231195727;
                const double limit =
                    Kokkos::sqrt(kChi) * (1.0 - 128.0 * 2.2204460492503131e-16);
                int count = 0;
                int invalid = 0;
                for (int i = 0; i < n; ++i) {
                    const double a = alpha(i);
                    const double d = factor_view(i, i);
                    const double qi = q(i);
                    if (!(qi > 0.0) || !Kokkos::isfinite(qi) ||
                        !Kokkos::isfinite(a) || !(d > 0.0)) {
                        invalid = 1;
                        z2(i) = 0.0;
                    } else {
                        z2(i) = a * a / qi;
                        if (Kokkos::abs(a) * d < limit) ++count;
                    }
                }
                below() = count;
                bad() = invalid;
            });
        Kokkos::sort(exec, z2);
        Kokkos::parallel_for(
            "gpr loo calibration", Kokkos::RangePolicy<Exec>(exec, 0, 1),
            KOKKOS_LAMBDA(const int) {
                constexpr double kChi = 0.4549364231195727;
                if (bad() != 0 || below() > n / 2) {
                    stats_view(1) = 1.0;
                    return;
                }
                const double median = (n % 2 == 1)
                                          ? z2(n / 2)
                                          : 0.5 * (z2(n / 2 - 1) + z2(n / 2));
                const double scale = median / kChi;
                stats_view(1) =
                    (Kokkos::isfinite(scale) && scale > 1.0) ? scale : 1.0;
            });
    }

    double downloadObjective()
    {
        publishCalibration();
        double host[2] = {};
        Kokkos::View<double*, Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            raw(host, 2);
        detail::audited_deep_copy(exec, raw, posterior.scalar_workspace(),
                                  kokkosFitScalarBytes(),
                                  detail::CopyRole::ToHost);
        exec.fence("gpr resident objective");
        stats.output_bytes += kokkosFitScalarBytes();
        cached_nll_ = host[0];
        calibration_ = host[1];
        return host[0];
    }

    double downloadCalibrationScale()
    {
        publishCalibration();
        double host = 0.0;
        const auto scale = Kokkos::subview(posterior.scalar_workspace(), 1);
        Kokkos::View<double, Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            raw(&host);
        detail::audited_deep_copy(exec, raw, scale, sizeof(double),
                                  detail::CopyRole::ToHost);
        exec.fence("gpr calibration scale");
        stats.output_bytes += sizeof(double);
        calibration_ = host;
        return host;
    }
    void release()
    {
        factor.reset();
        training = DescriptorRows{};
        query = DescriptorRows{};
        pairs = {};
        first = {};
        second = {};
        pair_type = {};
        frozen = {};
        covariance = {};
        cross = {};
        targets = {};
        noise = {};
        lengths = {};
        prior = {};
        pair_index = {};
        hyper = {};
    }
};

KokkosMolecularPosterior::KokkosMolecularPosterior(
    const AtomsConfiguration& configuration, double far)
{
    detail::ensure_kokkos();
    impl_ = std::make_shared<Impl>(configuration, far);
    Kokkos::push_finalize_hook([weak = std::weak_ptr<Impl>(impl_)] {
        if (auto owner = weak.lock()) {
            owner->exec.fence("gpr finalize molecular posterior");
            owner->release();
        }
    });
}
KokkosMolecularPosterior::~KokkosMolecularPosterior()
{
    if (impl_ && !Kokkos::is_finalized()) {
        impl_->exec.fence("gpr destroy molecular posterior");
        impl_->release();
    }
}
bool KokkosMolecularPosterior::matchesConfiguration(const AtomsConfiguration& c,
                                                    double far) const
{
    const auto& a = impl_->conf;
    return far == impl_->far_radius && c.n_pt == a.n_pt &&
           c.pair_cutoff == a.pair_cutoff &&
           c.pair_cutoff_width == a.pair_cutoff_width &&
           identical(c.atoms_mov.type.cast<double>(),
                     a.atoms_mov.type.cast<double>()) &&
           identical(c.atoms_mov.positions, a.atoms_mov.positions) &&
           identical(c.atoms_froz_active.positions,
                     a.atoms_froz_active.positions) &&
           identical(c.atoms_froz_active.type.cast<double>(),
                     a.atoms_froz_active.type.cast<double>()) &&
           identical(c.pairtype.cast<double>(), a.pairtype.cast<double>()) &&
           std::equal(c.cell, c.cell + 9, a.cell);
}

double KokkosMolecularPosterior::condition(
    const EigenMatrix& rows, const Eigen::VectorXd& channels,
    const Eigen::VectorXd& y, const Eigen::VectorXd& noise,
    const Eigen::VectorXd& lengths, double magnitude, double constant,
    double nugget, double jitter, bool append_only)
{
    auto& s = *impl_;
    if (lengths.size() != s.types || !(lengths.array() > 0).all() ||
        !lengths.allFinite())
        throw std::invalid_argument(
            "molecular kernel lengths must be finite and positive");
    if (rows.rows() != channels.size() || rows.rows() != y.size() ||
        rows.rows() != noise.size() || !y.allFinite() || !noise.allFinite() ||
        !(noise.array() >= 0.0).all() || !std::isfinite(magnitude) ||
        magnitude < 0.0 || !std::isfinite(constant) || constant < 0.0 ||
        !std::isfinite(nugget) || nugget < 0.0 || !std::isfinite(jitter) ||
        jitter < 0.0)
        throw std::invalid_argument("invalid molecular conditioning inputs");
    s.validateRows(rows, channels, s.moving);
    const bool same_parameters =
        valid() && sameVector(lengths, s.length_witness) &&
        magnitude == s.hyper.magnitude && constant == s.hyper.energy_constant &&
        nugget == s.nugget && jitter == s.configured_jitter;
    const bool same_rows = same_parameters &&
                           identical(rows, s.training.witness) &&
                           sameVector(channels, s.training.indices) &&
                           sameVector(noise, s.noise_witness);
    if (same_rows && sameVector(y, s.target_witness) &&
        std::isfinite(s.cached_nll_)) {
        ++s.stats.reuses;
        return s.cached_nll_;
    }
    if (same_rows) {
        setTargets(y);
        s.posterior.refresh_objective_on_device();
        return s.downloadObjective();
    }
    const Eigen::Index old = s.posterior.rows(), extra = rows.rows() - old;
    const bool prefix =
        same_parameters && extra > 0 && nugget == 0.0 &&
        identical(EigenMatrix(rows.topRows(old)), s.training.witness) &&
        sameVector(Eigen::VectorXd(channels.head(old)), s.training.indices) &&
        sameVector(Eigen::VectorXd(noise.head(old)), s.noise_witness);
    if (append_only && !prefix) return std::numeric_limits<double>::infinity();
    if (prefix) {
        const EigenMatrix tail_rows = rows.bottomRows(extra);
        const Eigen::VectorXd tail_channels = channels.tail(extra);
        const Eigen::VectorXd tail_y = y.tail(extra);
        const Eigen::VectorXd tail_noise = noise.tail(extra);
        s.append_pack = s.uploadBytes(
            s.packRows(4, tail_rows, tail_channels, &tail_y, &tail_noise,
                       nullptr, 0, 0, 0, 0, nullptr, 0),
            "gpr append pack");
        const auto layout = kokkosPackLayout(4, static_cast<int>(extra),
                                             static_cast<int>(rows.cols()), 0);
        const int known = static_cast<int>(s.training.coordinates.extent(0));
        int added = 0;
        for (Eigen::Index row = 0; row < extra; ++row) {
            bool seen = false;
            for (Eigen::Index earlier = 0; earlier < old && !seen; ++earlier)
                seen = rows.row(row + old) == s.training.witness.row(earlier);
            for (Eigen::Index earlier = 0; earlier < row && !seen; ++earlier)
                seen = tail_rows.row(row) == tail_rows.row(earlier);
            if (!seen) ++added;
        }
        DescriptorRows enlarged;
        enlarged.channel = V::ivector("gpr observation channel", rows.rows());
        enlarged.geometry = V::ivector("gpr observation geometry", rows.rows());
        enlarged.coordinates =
            V::matrix("gpr compact coordinates", known + added, rows.cols());
        const auto old_channel = s.training.channel;
        const auto old_geometry = s.training.geometry;
        const auto old_xyz = s.training.coordinates;
        const auto raw = s.aliasMatrix(s.append_pack, layout.off_rows,
                                       static_cast<int>(extra),
                                       static_cast<int>(rows.cols()));
        const auto tail_channel = s.aliasInts(
            s.append_pack, layout.off_channels, static_cast<int>(extra));
        const auto channel = enlarged.channel;
        const auto geometry = enlarged.geometry;
        const auto compact = enlarged.coordinates;
        const int cols = static_cast<int>(rows.cols());
        const int extra_n = static_cast<int>(extra);
        const int old_n = static_cast<int>(old);
        Kokkos::parallel_for(
            "gpr append geometries", Kokkos::RangePolicy<Exec>(s.exec, 0, 1),
            KOKKOS_LAMBDA(const int) {
                for (int i = 0; i < old_n; ++i) {
                    channel(i) = old_channel(i);
                    geometry(i) = old_geometry(i);
                }
                for (int g = 0; g < known; ++g)
                    for (int c = 0; c < cols; ++c)
                        compact(g, c) = old_xyz(g, c);
                int next = known;
                for (int row = 0; row < extra_n; ++row) {
                    int id = -1;
                    for (int earlier = 0; earlier < next; ++earlier) {
                        bool same = true;
                        for (int c = 0; c < cols; ++c)
                            same = same && compact(earlier, c) == raw(row, c);
                        if (same) {
                            id = earlier;
                            break;
                        }
                    }
                    if (id < 0) {
                        id = next++;
                        for (int c = 0; c < cols; ++c)
                            compact(id, c) = raw(row, c);
                    }
                    channel(old_n + row) = tail_channel(row);
                    geometry(old_n + row) = id;
                }
            });
        enlarged.q = V::matrix("gpr inverse distances", known + added,
                               s.pairs.extent(0));
        enlarged.spatial = Spatial("gpr pair Cartesian slopes", known + added,
                                   s.pairs.extent(0), 3);
        const auto old_q = s.training.q;
        const auto old_spatial = s.training.spatial;
        const auto q = enlarged.q;
        const auto spatial = enlarged.spatial;
        Kokkos::parallel_for(
            "gpr copy resident descriptors",
            Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>(
                s.exec, {0L, 0L},
                {static_cast<long>(known),
                 static_cast<long>(s.pairs.extent(0))}),
            KOKKOS_LAMBDA(const int g, const int p) {
                q(g, p) = old_q(g, p);
                for (int d = 0; d < 3; ++d)
                    spatial(g, p, d) = old_spatial(g, p, d);
            });
        s.descriptor_status =
            Kokkos::View<int, V::memory_space>("gpr descriptor status");
        const auto cleared = s.descriptor_status;
        Kokkos::parallel_for(
            "gpr clear descriptor status",
            Kokkos::RangePolicy<Exec>(s.exec, 0, 1),
            KOKKOS_LAMBDA(const int) { cleared() = 0; });
        const auto vocabulary = s.pairs;
        const auto fixed = s.frozen;
        const auto periodic = s.cell;
        const int nm = s.moving;
        const double R = s.cutoff, shell = s.width;
        const auto invalid = s.descriptor_status;
        Kokkos::parallel_for(
            "gpr append descriptors",
            Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>(
                s.exec, {static_cast<long>(known), 0L},
                {static_cast<long>(known + added),
                 static_cast<long>(s.pairs.extent(0))}),
            DescriptorKernel{compact, q, spatial, vocabulary, fixed, periodic,
                             nm, R, shell, invalid});
        s.exec.fence("gpr append descriptors");
        auto tail = enlarged.rows(s.first, s.second);
        tail.channel =
            Kokkos::subview(enlarged.channel, std::make_pair(old, rows.rows()));
        tail.geometry = Kokkos::subview(enlarged.geometry,
                                        std::make_pair(old, rows.rows()));
        V::matrix cross("gpr append cross", old, extra),
            diagonal("gpr append diagonal", extra, extra);
        kokkos_joint::assemble_rectangular(s.exec,
                                           s.training.rows(s.first, s.second),
                                           tail, s.pair_index, s.hyper, cross);
        kokkos_joint::assemble_training(s.exec, tail, s.pair_index, s.hyper,
                                        0.0, {}, diagonal);
        const auto tail_noise_view = s.aliasVector(
            s.append_pack, layout.off_noise, static_cast<int>(extra));
        const auto tail_y_view = s.aliasVector(
            s.append_pack, layout.off_targets, static_cast<int>(extra));
        V::vector device_noise("gpr observation noise", rows.rows());
        V::vector device_targets("gpr observation targets", rows.rows());
        const auto old_noise = s.noise;
        const auto old_targets = s.targets;
        Kokkos::parallel_for(
            "gpr join appended observations",
            Kokkos::RangePolicy<Exec>(s.exec, 0, rows.rows()),
            KOKKOS_LAMBDA(const int i) {
                if (i < old_n) {
                    device_noise(i) = old_noise(i);
                    device_targets(i) = old_targets(i);
                } else {
                    device_noise(i) = tail_noise_view(i - old_n);
                    device_targets(i) = tail_y_view(i - old_n);
                    diagonal(i - old_n, i - old_n) +=
                        tail_noise_view(i - old_n) + jitter;
                }
            });
        const double marker =
            s.posterior.append(cross, diagonal, device_targets, false);
        if (s.posterior.valid() && std::isfinite(marker)) {
            enlarged.witness = rows;
            enlarged.indices = channels;
            s.training = std::move(enlarged);
            s.targets = device_targets;
            s.noise = device_noise;
            s.target_witness = y;
            s.noise_witness = noise;
            s.predicted = false;
            s.factor = std::shared_ptr<const KokkosFactor>(new KokkosFactor(
                detail::KokkosDeviceFactor{s.posterior.factor()}));
            ++s.stats.appends;
            ++s.stats.descriptor_builds;
            s.stats.descriptor_entries += 4 * added * s.pairs.extent(0);
            return s.downloadObjective();
        }
        if (append_only) return std::numeric_limits<double>::infinity();
    }
    const bool hyper_only = valid() && identical(rows, s.training.witness) &&
                            sameVector(channels, s.training.indices) &&
                            sameVector(noise, s.noise_witness) &&
                            sameVector(y, s.target_witness);
    if (hyper_only) {
        s.predicted = false;
        s.hyper_pack =
            s.uploadBytes(s.packRows(2, EigenMatrix(), Eigen::VectorXd(),
                                     nullptr, nullptr, &lengths, magnitude,
                                     constant, nugget, jitter, nullptr, 0),
                          "gpr hyperparameter pack");
        const auto layout =
            kokkosPackLayout(2, 0, 0, static_cast<int>(lengths.size()));
        s.lengths = s.aliasVector(s.hyper_pack, layout.off_lengths,
                                  static_cast<int>(lengths.size()));
        s.hyper = {s.lengths, magnitude, constant};
        s.nugget = nugget;
        s.configured_jitter = jitter;
        s.length_witness = lengths;
    } else {
        s.training_pack = s.uploadBytes(
            s.packRows(1, rows, channels, &y, &noise, &lengths, magnitude,
                       constant, nugget, jitter, nullptr, 0),
            "gpr conditioning pack");
        const auto layout = kokkosPackLayout(1, static_cast<int>(rows.rows()),
                                             static_cast<int>(rows.cols()),
                                             static_cast<int>(lengths.size()));
        const auto raw = s.aliasMatrix(s.training_pack, layout.off_rows,
                                       layout.n, layout.cols);
        const auto encoded =
            s.aliasInts(s.training_pack, layout.off_channels, layout.n);
        s.lengths =
            s.aliasVector(s.training_pack, layout.off_lengths, layout.types);
        s.targets =
            s.aliasVector(s.training_pack, layout.off_targets, layout.n);
        s.noise = s.aliasVector(s.training_pack, layout.off_noise, layout.n);
        s.hyper = {s.lengths, magnitude, constant};
        s.nugget = nugget;
        s.configured_jitter = jitter;
        s.length_witness = lengths;
        s.target_witness = y;
        s.noise_witness = noise;
        s.factor.reset();
        s.predicted = false;
        s.describe(s.training, raw, encoded, s.countUnique(rows), rows,
                   channels);
    }
    const auto observations = s.training.rows(s.first, s.second);
    s.covariance =
        V::matrix("gpr resident joint covariance", rows.rows(), rows.rows());
    // The stored covariance keeps the constant block. Leave-one-out
    // refactorizes that matrix. The factor sees the sexpat kernel plus
    // the separated constant nugget, then the same post-factor rank-one
    // update the host applies to L.
    kokkos_joint::assemble_training(s.exec, observations, s.pair_index, s.hyper,
                                    nugget, {}, s.covariance, true);
    V::matrix factor_kernel("gpr resident factor covariance", rows.rows(),
                            rows.rows());
    kokkos_joint::assemble_training(s.exec, observations, s.pair_index, s.hyper,
                                    nugget, {}, factor_kernel, false);
    V::vector constant_update("gpr constant rank update", rows.rows());
    const double amplitude = std::sqrt(constant);
    const auto energy = observations.channel;
    Kokkos::parallel_for(
        "gpr constant rank update",
        Kokkos::RangePolicy<Exec>(s.exec, 0, rows.rows()),
        KOKKOS_LAMBDA(const int row) {
            constant_update(row) = energy(row) == 0 ? amplitude : 0.0;
        });
    ++s.stats.factorizations;
    const double marker = s.posterior.condition(
        factor_kernel, s.targets, s.noise, constant_update, jitter, false);
    if (!s.posterior.valid() || !std::isfinite(marker))
        return std::numeric_limits<double>::infinity();
    s.factor = std::shared_ptr<const KokkosFactor>(
        new KokkosFactor(detail::KokkosDeviceFactor{s.posterior.factor()}));
    return s.downloadObjective();
}
bool KokkosMolecularPosterior::canAppend(Eigen::Index observation_rows,
                                         const Eigen::VectorXd& noise,
                                         const Eigen::VectorXd& lengths,
                                         double magnitude, double constant,
                                         double jitter) const
{
    const auto& s = *impl_;
    // The inverse-distance table has one row per distinct coordinate, which
    // equals the observation count when channel rows do not collapse.
    return valid() && s.nugget == 0.0 &&
           observation_rows > static_cast<Eigen::Index>(s.posterior.rows()) &&
           sameVector(noise, s.noise_witness) &&
           sameVector(lengths, s.length_witness) &&
           magnitude == s.hyper.magnitude &&
           constant == s.hyper.energy_constant && jitter == s.configured_jitter;
}
std::array<double, 2> KokkosMolecularPosterior::objectiveParts()
{
    return impl_->posterior.objective_parts();
}
Eigen::VectorXd KokkosMolecularPosterior::downloadInverseDiagonal()
{
    Eigen::VectorXd result;
    detail::to_eigen(impl_->posterior.inverse_diagonal(), result);
    impl_->stats.output_bytes += result.size() * sizeof(double);
    return result;
}
Eigen::VectorXd KokkosMolecularPosterior::gradient(double differentiable_noise)
{
    if (!valid())
        throw std::logic_error(
            "gradient requires a conditioned molecular posterior");
    auto& s = *impl_;
    const auto weight = s.posterior.objective_weight();
    V::vector contracted("gpr kernel parameter contractions", s.types + 2);
    kokkos_joint::contract_kernel_derivatives(
        s.exec, s.training.rows(s.first, s.second), s.pair_index, s.hyper,
        s.nugget, weight, contracted);
    const int out_n = s.types + 1 + (differentiable_noise > 0.0);
    V::vector packed("gpr kernel gradient", out_n);
    const int types = s.types;
    const double noise = differentiable_noise;
    const int n = static_cast<int>(s.posterior.rows());
    Kokkos::parallel_for(
        "gpr pack kernel gradient", Kokkos::RangePolicy<Exec>(s.exec, 0, 1),
        KOKKOS_LAMBDA(const int) {
            packed(0) = contracted(0);
            for (int g = 0; g < types; ++g)
                packed(1 + g) = contracted(2 + g);
            if (noise > 0.0) {
                double trace = 0.0;
                for (int i = 0; i < n; ++i)
                    trace += weight(i, i);
                packed(out_n - 1) = noise * trace;
            }
        });
    Eigen::VectorXd result;
    detail::to_eigen(packed, result);
    s.stats.output_bytes += result.size() * sizeof(double);
    return result;
}
void KokkosMolecularPosterior::predict(const EigenMatrix& rows,
                                       const Eigen::VectorXd& channels,
                                       Eigen::VectorXd* mean,
                                       Eigen::VectorXd* variance)
{
    if (!valid())
        throw std::logic_error(
            "prediction requires a conditioned molecular posterior");
    auto& s = *impl_;
    s.validateRows(rows, channels, s.moving);
    const bool cached = identical(s.query.witness, rows) &&
                        sameVector(s.query.indices, channels);
    if (!cached) {
        s.query_pack =
            s.uploadBytes(s.packRows(3, rows, channels, nullptr, nullptr,
                                     nullptr, 0, 0, 0, 0, nullptr, 0),
                          "gpr query pack");
        const auto layout = kokkosPackLayout(3, static_cast<int>(rows.rows()),
                                             static_cast<int>(rows.cols()), 0);
        const auto raw =
            s.aliasMatrix(s.query_pack, layout.off_rows, layout.n, layout.cols);
        const auto encoded =
            s.aliasInts(s.query_pack, layout.off_channels, layout.n);
        s.describe(s.query, raw, encoded, s.countUnique(rows), rows, channels);
        s.predicted = false;
    }
    if (!s.predicted) {
        s.cross = V::matrix("gpr resident cross covariance", s.posterior.rows(),
                            rows.rows());
        s.prior = V::vector("gpr resident query diagonal", rows.rows());
        kokkos_joint::assemble_rectangular(
            s.exec, s.training.rows(s.first, s.second),
            s.query.rows(s.first, s.second), s.pair_index, s.hyper, s.cross);
        kokkos_joint::assemble_diagonal(s.exec, s.query.rows(s.first, s.second),
                                        s.pair_index, s.hyper, 0.0, {},
                                        s.prior);
        s.posterior.predict(s.cross, s.prior);
        s.predicted = true;
    }
    if (mean) {
        detail::to_eigen(s.posterior.mean(), *mean);
        s.stats.output_bytes += mean->size() * sizeof(double);
    }
    if (variance) {
        detail::to_eigen(s.posterior.variance(), *variance);
        s.stats.output_bytes += variance->size() * sizeof(double);
    }
}
void KokkosMolecularPosterior::setTargets(const Eigen::VectorXd& targets)
{
    auto& s = *impl_;
    if (sameVector(s.target_witness, targets)) return;
    const auto layout =
        kokkosPackLayout(7, static_cast<int>(targets.size()), 0, 0);
    EigenMatrix empty;
    Eigen::VectorXd no_channel;
    s.append_pack =
        s.uploadBytes(s.packRows(7, empty, no_channel, &targets, nullptr,
                                 nullptr, 0, 0, 0, 0, nullptr, 0),
                      "gpr target pack");
    s.targets = s.aliasVector(s.append_pack, layout.off_targets,
                              static_cast<int>(targets.size()));
    s.posterior.set_targets(s.targets);
    s.target_witness = targets;
    s.predicted = false;
    s.cached_nll_ = std::numeric_limits<double>::quiet_NaN();
}
bool KokkosMolecularPosterior::valid() const noexcept
{
    return impl_->factor && impl_->posterior.valid();
}
Eigen::Index KokkosMolecularPosterior::order() const noexcept
{
    return impl_->posterior.rows();
}
std::shared_ptr<const KokkosFactor> KokkosMolecularPosterior::factorHandle()
    const
{
    return impl_->factor;
}
EigenMatrix KokkosMolecularPosterior::downloadFactor() const
{
    EigenMatrix result;
    detail::to_eigen(impl_->posterior.factor(), result);
    impl_->stats.output_bytes += result.size() * sizeof(double);
    return result;
}
Eigen::VectorXd KokkosMolecularPosterior::downloadWhitenedTargets() const
{
    Eigen::VectorXd result;
    detail::to_eigen(impl_->posterior.whitened_targets(), result);
    impl_->stats.output_bytes += result.size() * sizeof(double);
    return result;
}
Eigen::VectorXd KokkosMolecularPosterior::downloadAlpha() const
{
    Eigen::VectorXd result;
    detail::to_eigen(impl_->posterior.alpha(), result);
    impl_->stats.output_bytes += result.size() * sizeof(double);
    return result;
}
Eigen::VectorXd KokkosMolecularPosterior::downloadFactorDiagonal() const
{
    auto& s = *impl_;
    const auto factor = s.posterior.factor();
    const std::size_t order = factor.extent(0);
    V::vector diagonal("gpr factor diagonal", order);
    Kokkos::parallel_for(
        "gpr factor diagonal", Kokkos::RangePolicy<Exec>(s.exec, 0, order),
        KOKKOS_LAMBDA(const std::size_t i) { diagonal(i) = factor(i, i); });
    Eigen::VectorXd result;
    detail::to_eigen(diagonal, result);
    s.stats.output_bytes += result.size() * sizeof(double);
    return result;
}
const EigenMatrix& KokkosMolecularPosterior::trainingRows() const
{
    return impl_->training.witness;
}
const Eigen::VectorXd& KokkosMolecularPosterior::trainingChannels() const
{
    return impl_->training.indices;
}
bool KokkosMolecularPosterior::matchesTraining(
    const EigenMatrix& rows, const Eigen::VectorXd& channels,
    const Eigen::VectorXd& noise, const Eigen::VectorXd& lengths,
    double magnitude, double constant, double nugget, double jitter) const
{
    const auto& s = *impl_;
    return valid() && sameVector(lengths, s.length_witness) &&
           magnitude == s.hyper.magnitude &&
           constant == s.hyper.energy_constant && nugget == s.nugget &&
           jitter == s.configured_jitter &&
           identical(rows, s.training.witness) &&
           sameVector(channels, s.training.indices) &&
           sameVector(noise, s.noise_witness);
}
double KokkosMolecularPosterior::cachedCalibration() const
{
    return impl_->calibration_;
}
double KokkosMolecularPosterior::refreshCalibration()
{
    if (!valid())
        throw std::logic_error(
            "calibration requires a conditioned molecular posterior");
    return impl_->downloadCalibrationScale();
}
double KokkosMolecularPosterior::cachedObjective() const
{
    return impl_->cached_nll_;
}
KokkosMolecularPosterior::LeaveOneOutReport
KokkosMolecularPosterior::leaveOneOut(double nominal_probability,
                                      double variance_scale) const
{
    if (!valid())
        throw std::logic_error(
            "leave-one-out requires a conditioned molecular posterior");
    auto& s = *impl_;
    const double central = 0.5 * (1.0 + nominal_probability);
    if (!(nominal_probability > 0.0 && nominal_probability < 1.0) ||
        !(variance_scale > 0.0))
        throw std::invalid_argument("invalid leave-one-out calibration");
    const double quantile =
        math::DistributionFunctions().normalCDFInverse(central, 0.0, 1.0);
    const int n = static_cast<int>(s.posterior.rows());
    Kokkos::View<double*, V::memory_space> report("gpr loo report", 7);
    double precise[7] = {};
    s.exec.fence("gpr leave one out factor");
    const bool host_factor =
        Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                   V::memory_space>::accessible &&
        s.covariance.extent(0) == static_cast<std::size_t>(n) &&
        s.noise.extent(0) == static_cast<std::size_t>(n) &&
        s.targets.extent(0) == static_cast<std::size_t>(n) &&
        extended_precision_loo(
            s.covariance.data(), static_cast<int>(s.covariance.stride(1)),
            s.targets.data(), s.noise.data(), s.configured_jitter, n,
            variance_scale, quantile, precise);
    if (host_factor) {
        for (int i = 0; i < 7; ++i)
            report(i) = precise[i];
    } else {
        const auto alpha = s.posterior.alpha();
        const auto q = s.posterior.inverse_diagonal();
        Kokkos::parallel_for(
            "gpr leave one out", Kokkos::RangePolicy<Exec>(s.exec, 0, 1),
            KOKKOS_LAMBDA(const int) {
                double sum = 0, sumsq = 0, sum_lpd = 0;
                int covered = 0;
                for (int i = 0; i < n; ++i) {
                    const double qi = q(i);
                    const double weight = alpha(i);
                    const double z = weight / Kokkos::sqrt(qi);
                    const double physical = variance_scale / qi;
                    const double lpd =
                        -0.5 *
                        (Kokkos::log(2.0 * 3.14159265358979323846 * physical) +
                         z * z);
                    sum += z;
                    sumsq += z * z;
                    sum_lpd += lpd;
                    if (Kokkos::abs(z) <= quantile) ++covered;
                }
                const double count = static_cast<double>(n);
                const double rms = Kokkos::sqrt(sumsq / count);
                int calibrated = 0;
                for (int i = 0; i < n; ++i) {
                    const double z = alpha(i) / Kokkos::sqrt(q(i));
                    if (Kokkos::abs(z) <= quantile * rms) ++calibrated;
                }
                report(0) = count;
                report(1) = static_cast<double>(covered) / count;
                report(2) = static_cast<double>(calibrated) / count;
                report(3) = rms;
                report(4) = sum / count;
                report(5) = rms;
                report(6) = sum_lpd / count;
            });
    }
    double host[7] = {};
    Kokkos::View<double*, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        raw(host, 7);
    detail::audited_deep_copy(s.exec, raw, report, 7 * sizeof(double),
                              detail::CopyRole::ToHost);
    s.exec.fence("gpr leave one out report");
    s.stats.output_bytes += 7 * sizeof(double);
    LeaveOneOutReport result;
    result.components = static_cast<std::uint64_t>(host[0]);
    result.nominal_probability = nominal_probability;
    result.empirical_coverage = host[1];
    result.calibrated_coverage = host[2];
    result.calibration_scale = host[3];
    result.mean_standardized_residual = host[4];
    result.rms_standardized_residual = host[5];
    result.mean_log_predictive_density = host[6];
    return result;
}
double KokkosMolecularPosterior::directionalCurvature(
    const Eigen::VectorXd& direction)
{
    if (!valid())
        throw std::logic_error(
            "curvature requires a conditioned molecular posterior");
    auto& s = *impl_;
    s.hyper_pack =
        s.uploadBytes(s.packRows(5, EigenMatrix(), Eigen::VectorXd(), nullptr,
                                 nullptr, nullptr, 0, 0, 0, 0, &direction, 0),
                      "gpr curvature pack");
    const auto layout =
        kokkosPackLayout(5, static_cast<int>(direction.size()), 0, 0);
    const auto device_direction = s.aliasVector(
        s.hyper_pack, layout.off_direction, static_cast<int>(direction.size()));
    const int n = static_cast<int>(s.posterior.rows());
    V::matrix first("gpr directional first", n, n),
        second("gpr directional second", n, n);
    kokkos_joint::assemble_directional(
        s.exec, s.training.rows(s.first, s.second), s.pair_index, s.hyper,
        s.nugget, s.noise, device_direction, first, second);
    V::matrix solved("gpr directional solve", n, n);
    const auto factor = s.posterior.factor();
    const auto alpha = s.posterior.alpha();
    Kokkos::parallel_for(
        "gpr copy directional derivative",
        Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>(s.exec, {0, 0}, {n, n}),
        KOKKOS_LAMBDA(const int i, const int j) {
            solved(i, j) = first(i, j);
        });
    // C^{-1} dK, not L^{-1} dK. The log-determinant term is
    // tr((C^{-1} dK)^2) = sum_ij S_ij S_ji.
    detail::solve_lower(s.exec, factor, solved, false);
    detail::solve_lower(s.exec, factor, solved, true);
    V::vector right("gpr curvature right hand side", n);
    Kokkos::parallel_for(
        "gpr curvature matvec", Kokkos::RangePolicy<Exec>(s.exec, 0, n),
        KOKKOS_LAMBDA(const int i) {
            double sum = 0;
            for (int j = 0; j < n; ++j)
                sum += first(i, j) * alpha(j);
            right(i) = sum;
        });
    V::matrix column("gpr curvature column", n, 1);
    Kokkos::parallel_for(
        "gpr curvature column", Kokkos::RangePolicy<Exec>(s.exec, 0, n),
        KOKKOS_LAMBDA(const int i) { column(i, 0) = right(i); });
    detail::solve_lower(s.exec, factor, column, false);
    detail::solve_lower(s.exec, factor, column, true);
    V::matrix second_solved("gpr second derivative solve", n, n);
    Kokkos::parallel_for(
        "gpr copy second derivative",
        Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>(s.exec, {0, 0}, {n, n}),
        KOKKOS_LAMBDA(const int i, const int j) {
            second_solved(i, j) = second(i, j);
        });
    detail::solve_lower(s.exec, factor, second_solved, false);
    detail::solve_lower(s.exec, factor, second_solved, true);
    Kokkos::View<double, V::memory_space> value("gpr directional curvature");
    Kokkos::parallel_for(
        "gpr reduce directional curvature",
        Kokkos::RangePolicy<Exec>(s.exec, 0, 1), KOKKOS_LAMBDA(const int) {
            double trace_adad = 0, quad = 0, alpha_e = 0, trace_ae = 0;
            for (int i = 0; i < n; ++i) {
                double e_alpha = 0;
                for (int j = 0; j < n; ++j) {
                    trace_adad += solved(i, j) * solved(j, i);
                    e_alpha += second(i, j) * alpha(j);
                }
                alpha_e += alpha(i) * e_alpha;
                quad += right(i) * column(i, 0);
                trace_ae += second_solved(i, i);
            }
            value() = 0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e);
        });
    double host = 0;
    Kokkos::View<double, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        raw(&host);
    detail::audited_deep_copy(s.exec, raw, value, sizeof(double),
                              detail::CopyRole::ToHost);
    s.exec.fence("gpr directional curvature");
    s.stats.output_bytes += sizeof(double);
    return host;
}
bool KokkosMolecularPosterior::meanHessianAction(
    const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
    double output_scale, Eigen::VectorXd& action)
{
    auto& s = *impl_;
    const int dof = static_cast<int>(position.size());
    if (!valid() || direction.size() != dof || dof != 3 * s.moving ||
        !position.allFinite() || !direction.allFinite() ||
        !std::isfinite(output_scale))
        return false;
    EigenMatrix query(1, dof);
    query.row(0) = position.transpose();
    Eigen::VectorXd channel(1);
    channel(0) = 0;
    s.append_pack =
        s.uploadBytes(s.packRows(6, query, channel, nullptr, nullptr, nullptr,
                                 0, 0, 0, 0, &direction, output_scale),
                      "gpr hessian pack");
    const auto layout = kokkosPackLayout(6, 1, dof, 0);
    DescriptorRows local;
    const auto raw = s.aliasMatrix(s.append_pack, layout.off_rows, 1, dof);
    const auto encoded = s.aliasInts(s.append_pack, layout.off_channels, 1);
    s.describe(local, raw, encoded, 1, query, channel);
    const auto device_direction =
        s.aliasVector(s.append_pack, layout.off_direction, dof);
    const int n = static_cast<int>(s.posterior.rows());
    const int geometries = static_cast<int>(s.training.coordinates.extent(0));
    const int pairs = static_cast<int>(s.pairs.extent(0));
    V::matrix weights("gpr hessian weights", geometries, dof + 1);
    const auto alpha = s.posterior.alpha();
    const auto observation_channel = s.training.channel;
    const auto observation_geometry = s.training.geometry;
    const double scale = output_scale;
    Kokkos::parallel_for(
        "gpr clear hessian weights",
        Kokkos::RangePolicy<Exec>(s.exec, 0, geometries * (dof + 1)),
        KOKKOS_LAMBDA(const int idx) {
            weights(idx / (dof + 1), idx % (dof + 1)) = 0;
        });
    Kokkos::parallel_for(
        "gpr scatter hessian weights", Kokkos::RangePolicy<Exec>(s.exec, 0, n),
        KOKKOS_LAMBDA(const int row) {
            const int channel = observation_channel(row);
            const int geometry = observation_geometry(row);
            if (channel >= 0 && channel <= dof && geometry >= 0 &&
                geometry < geometries)
                Kokkos::atomic_add(&weights(geometry, channel),
                                   scale * alpha(row));
        });
    V::matrix slope_u("gpr hessian u", geometries, dof);
    V::matrix slope_v("gpr hessian v", geometries, dof);
    V::vector kernel_row("gpr hessian kernel", geometries);
    V::vector weighted_row("gpr hessian weighted scalar", geometries);
    V::vector pair_coeff("gpr hessian pair coefficient", pairs);
    V::vector device_action("gpr hessian action", dof);
    const auto train_q = s.training.q;
    const auto train_spatial = s.training.spatial;
    const auto query_q = local.q;
    const auto query_spatial = local.spatial;
    const auto vocabulary = s.pairs;
    const auto lengths = s.lengths;
    const double magnitude = s.hyper.magnitude;
    const int moving = s.moving;
    Kokkos::parallel_for(
        "gpr mean hessian action", Kokkos::RangePolicy<Exec>(s.exec, 0, 1),
        KOKKOS_LAMBDA(const int) {
            for (int d = 0; d < dof; ++d)
                device_action(d) = 0;
            for (int p = 0; p < pairs; ++p)
                pair_coeff(p) = 0;
            bool translation = true;
            for (int p = 0; p < pairs; ++p)
                translation = translation && vocabulary(p).second < moving;
            for (int g = 0; g < geometries; ++g) {
                for (int d = 0; d < dof; ++d) {
                    slope_u(g, d) = 0;
                    slope_v(g, d) = 0;
                }
                double distance = 0, scalar = weights(g, 0);
                for (int p = 0; p < pairs; ++p) {
                    const auto pair = vocabulary(p);
                    const double inverse = lengths(pair.type);
                    const double delta = train_q(g, p) - query_q(0, p);
                    double contraction = 0;
                    for (int d = 0; d < 3; ++d) {
                        const double left = weights(g, 3 * pair.first + d + 1);
                        const double right =
                            pair.second < moving
                                ? weights(g, 3 * pair.second + d + 1)
                                : 0.0;
                        contraction += (left - right) * train_spatial(g, p, d);
                    }
                    distance += inverse * delta * delta;
                    scalar -= 2.0 * inverse * delta * contraction;
                    for (int d = 0; d < 3; ++d) {
                        const double slope = query_spatial(0, p, d);
                        const double u = 2.0 * inverse * delta * slope;
                        const double v = 2.0 * inverse * contraction * slope;
                        slope_u(g, 3 * pair.first + d) += u;
                        slope_v(g, 3 * pair.first + d) += v;
                        if (pair.second < moving) {
                            slope_u(g, 3 * pair.second + d) -= u;
                            slope_v(g, 3 * pair.second + d) -= v;
                        }
                    }
                }
                kernel_row(g) = magnitude * Kokkos::exp(-distance);
                weighted_row(g) = kernel_row(g) * scalar;
                for (int p = 0; p < pairs; ++p) {
                    const auto pair = vocabulary(p);
                    const double inverse = lengths(pair.type);
                    const double delta = train_q(g, p) - query_q(0, p);
                    double contraction = 0;
                    for (int d = 0; d < 3; ++d) {
                        const double left = weights(g, 3 * pair.first + d + 1);
                        const double right =
                            pair.second < moving
                                ? weights(g, 3 * pair.second + d + 1)
                                : 0.0;
                        contraction += (left - right) * train_spatial(g, p, d);
                    }
                    pair_coeff(p) += 2.0 * inverse * kernel_row(g) *
                                     (delta * scalar + contraction);
                }
            }
            double scalar_sum = 0;
            for (int g = 0; g < geometries; ++g) {
                double ud = 0, vd = 0;
                for (int atom = 0; atom < moving; ++atom)
                    for (int d = 0; d < 3; ++d) {
                        double component = device_direction(3 * atom + d);
                        if (translation) component -= device_direction(d);
                        ud += slope_u(g, 3 * atom + d) * component;
                        vd += slope_v(g, 3 * atom + d) * component;
                    }
                const double left = weighted_row(g) * ud + kernel_row(g) * vd;
                const double right = kernel_row(g) * ud;
                for (int atom = 0; atom < moving; ++atom)
                    for (int d = 0; d < 3; ++d)
                        device_action(3 * atom + d) +=
                            slope_u(g, 3 * atom + d) * left +
                            slope_v(g, 3 * atom + d) * right;
                scalar_sum += weighted_row(g);
            }
            for (int p = 0; p < pairs; ++p) {
                const auto pair = vocabulary(p);
                if (pair.linear) continue;
                const double inverse = lengths(pair.type);
                double relative[3];
                for (int d = 0; d < 3; ++d) {
                    relative[d] = device_direction(3 * pair.first + d);
                    if (translation) relative[d] -= device_direction(d);
                    if (pair.second < moving) {
                        double other = device_direction(3 * pair.second + d);
                        if (translation) other -= device_direction(d);
                        relative[d] -= other;
                    }
                }
                for (int a = 0; a < 3; ++a) {
                    double hess = 0;
                    const double q = query_q(0, p);
                    for (int b = 0; b < 3; ++b) {
                        const double ga = query_spatial(0, p, a);
                        const double gb = query_spatial(0, p, b);
                        const double radial =
                            (a == b ? -(q * q * q) : 0.0) +
                            (q == 0.0 ? 0.0 : 3.0 * ga * gb / q);
                        const double outer =
                            2.0 * scalar_sum * inverse * ga * gb;
                        hess += (pair_coeff(p) * radial - outer) * relative[b];
                    }
                    device_action(3 * pair.first + a) += hess;
                    if (pair.second < moving)
                        device_action(3 * pair.second + a) -= hess;
                }
            }
        });
    detail::to_eigen(device_action, action);
    s.stats.output_bytes += action.size() * sizeof(double);
    return action.allFinite();
}
KokkosMolecularStats KokkosMolecularPosterior::stats() const
{
    auto result = impl_->stats;
    result.output_bytes += impl_->transfers.scalar_device_to_host_bytes;
    return result;
}
}  // namespace gpr::linalg
