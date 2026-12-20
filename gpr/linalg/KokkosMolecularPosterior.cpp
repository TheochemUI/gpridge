// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "KokkosMolecularPosterior.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

#include "../../structures/Structures.h"
#include "ExactSchur.h"
#include "KokkosDensePosterior.h"
#include "KokkosDeviceOps.h"
#include "KokkosJointKernel.h"
#include "TeamFactor.h"

namespace gpr::linalg {
namespace {
using Exec = detail::exec_space;
using V = kokkos_joint::Views<Exec>;
using Rows = kokkos_joint::JointRows<Exec>;
using Posterior = detail::KokkosDensePosterior<Exec>;
using Spatial = Kokkos::View<double***, Kokkos::LayoutLeft, V::memory_space>;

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
// The fixed pair vocabulary as the joint kernel reads it: the two atoms of a
// pair, the pairs of each moving atom, the pair two moving atoms share, and
// the type of a pair.
struct PairTopology {
    V::ivector first, second, atom_offsets, atom_pairs, shared_pair, pair_type;
};

struct DescriptorRows {
    V::matrix q;
    Spatial spatial;
    V::ivector channel, geometry;
    EigenMatrix witness;
    Eigen::VectorXd indices;
    Rows rows(const PairTopology& topology) const
    {
        return {q,
                {},
                channel,
                geometry,
                topology.first,
                topology.second,
                spatial,
                topology.atom_offsets,
                topology.atom_pairs,
                topology.shared_pair,
                topology.pair_type};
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
    V::ivector atom_offsets, atom_pairs, shared_pair;
    PairTopology topology() const
    {
        return {first,      second,      atom_offsets,
                atom_pairs, shared_pair, pair_type};
    }
    V::matrix frozen, cross;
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
    bool predicted_variance = false;
    bool predicted_stable_variance = false;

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
        // Pair tables are indexed by signed int: a * moving + b.
        if (conf.atoms_mov.type.size() > std::numeric_limits<int>::max() ||
            static_cast<long long>(moving) * moving - 1 >
                static_cast<long long>(std::numeric_limits<int>::max()))
            throw std::invalid_argument(
                "moving atom count exceeds the pair index range");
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
        frozen = upload(frozen_host, "gpr frozen positions");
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
        auto ph = Kokkos::create_mirror_view(pairs);
        first = V::ivector("gpr pair first", vocabulary.size());
        second = V::ivector("gpr pair second", vocabulary.size());
        pair_type = V::ivector("gpr pair type", vocabulary.size());
        auto f = Kokkos::create_mirror_view(first),
             s = Kokkos::create_mirror_view(second),
             t = Kokkos::create_mirror_view(pair_type);
        for (std::size_t p = 0; p < vocabulary.size(); ++p) {
            ph(p) = vocabulary[p];
            f(p) = ph(p).first;
            s(p) = ph(p).second;
            t(p) = ph(p).type;
        }
        detail::audited_deep_copy(exec, pairs, ph,
                                  detail::CopyRole::ToExecution);
        detail::audited_deep_copy(exec, first, f,
                                  detail::CopyRole::ToExecution);
        detail::audited_deep_copy(exec, second, s,
                                  detail::CopyRole::ToExecution);
        detail::audited_deep_copy(exec, pair_type, t,
                                  detail::CopyRole::ToExecution);
        // A Cartesian slope of a pair is nonzero only for its own atoms.
        // The pairs of each moving atom and the pair of two moving atoms
        // let a matrix entry visit those alone.
        std::vector<std::vector<int>> of_atom(moving);
        std::vector<int> shared(static_cast<std::size_t>(moving) * moving, -1);
        for (std::size_t p = 0; p < vocabulary.size(); ++p) {
            const int a = vocabulary[p].first, b = vocabulary[p].second;
            of_atom[a].push_back(static_cast<int>(p));
            if (b < moving) {
                of_atom[b].push_back(static_cast<int>(p));
                shared[static_cast<std::size_t>(a) * moving + b] =
                    static_cast<int>(p);
                shared[static_cast<std::size_t>(b) * moving + a] =
                    static_cast<int>(p);
            }
        }
        // By pair type, then by pair: the order in which the sums over all
        // pairs add the terms of one atom.
        for (auto& list: of_atom)
            std::stable_sort(list.begin(), list.end(), [&](int l, int r) {
                return vocabulary[l].type < vocabulary[r].type;
            });
        std::size_t adjacency = 0;
        for (const auto& list: of_atom)
            adjacency += list.size();
        if (adjacency >
            static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument(
                "molecular pair adjacency exceeds the index range");
        atom_offsets = V::ivector("gpr atom pair offsets", moving + 1);
        atom_pairs = V::ivector("gpr atom pairs", adjacency);
        shared_pair = V::ivector("gpr shared pair", shared.size());
        auto oh = Kokkos::create_mirror_view(atom_offsets),
             ah = Kokkos::create_mirror_view(atom_pairs),
             sh = Kokkos::create_mirror_view(shared_pair);
        int position = 0;
        for (int a = 0; a < moving; ++a) {
            oh(a) = position;
            for (const int pair: of_atom[a])
                ah(position++) = pair;
        }
        oh(moving) = position;
        for (std::size_t k = 0; k < shared.size(); ++k)
            sh(k) = shared[k];
        detail::audited_deep_copy(exec, atom_offsets, oh,
                                  detail::CopyRole::ToExecution);
        detail::audited_deep_copy(exec, atom_pairs, ah,
                                  detail::CopyRole::ToExecution);
        detail::audited_deep_copy(exec, shared_pair, sh,
                                  detail::CopyRole::ToExecution);
        exec.fence("gpr upload fixed pair vocabulary");
        stats.input_bytes +=
            vocabulary.size() * (sizeof(Pair) + 3 * sizeof(int)) +
            (moving + 1 + adjacency + shared.size()) * sizeof(int);
        pair_index =
            kokkos_joint::build_pair_type_index(exec, pair_type, types);
    }

    V::matrix upload(const EigenMatrix& host, const char* label)
    {
        V::matrix result(std::string(label), host.rows(), host.cols());
        detail::audited_deep_copy(exec, result, detail::wrap(host),
                                  host.size() * sizeof(double),
                                  detail::CopyRole::ToExecution);
        exec.fence("gpr molecular matrix input");
        stats.input_bytes += host.size() * sizeof(double);
        return result;
    }
    V::vector upload(const Eigen::VectorXd& host, const char* label)
    {
        V::vector result(std::string(label), host.size());
        detail::audited_deep_copy(exec, result, detail::wrap(host),
                                  host.size() * sizeof(double),
                                  detail::CopyRole::ToExecution);
        exec.fence("gpr molecular vector input");
        stats.input_bytes += host.size() * sizeof(double);
        return result;
    }
    bool describe(DescriptorRows& out, const EigenMatrix& input,
                  const Eigen::VectorXd& channels)
    {
        if (identical(out.witness, input) && sameVector(out.indices, channels))
            return false;
        if (input.cols() < 3 * moving || channels.size() != input.rows() ||
            !input.allFinite())
            throw std::invalid_argument(
                "molecular observation rows have incompatible dimensions");
        exec.fence("gpr recycle molecular descriptors");
        std::map<std::vector<double>, int> unique;
        std::vector<std::vector<double>> positions;
        std::vector<int> mapping(input.rows());
        for (Eigen::Index row = 0; row < input.rows(); ++row) {
            if (!std::isfinite(channels(row)) || channels(row) < 0 ||
                channels(row) > 3 * moving ||
                std::floor(channels(row)) != channels(row))
                throw std::invalid_argument(
                    "invalid Cartesian observation channel");
            std::vector<double> key(3 * moving);
            for (int c = 0; c < 3 * moving; ++c)
                key[c] = input(row, c);
            auto [it, inserted] = unique.emplace(key, positions.size());
            if (inserted) positions.push_back(std::move(key));
            mapping[row] = it->second;
        }
        EigenMatrix host(positions.size(), 3 * moving);
        for (std::size_t r = 0; r < positions.size(); ++r)
            for (int c = 0; c < 3 * moving; ++c)
                host(r, c) = positions[r][c];
        const auto xyz = upload(host, "gpr compact coordinates");
        out.channel = V::ivector("gpr observation channel", input.rows());
        out.geometry = V::ivector("gpr observation geometry", input.rows());
        auto ch = Kokkos::create_mirror_view(out.channel),
             map = Kokkos::create_mirror_view(out.geometry);
        for (Eigen::Index r = 0; r < input.rows(); ++r) {
            ch(r) = channels(r);
            map(r) = mapping[r];
        }
        detail::audited_deep_copy(exec, out.channel, ch,
                                  detail::CopyRole::ToExecution);
        detail::audited_deep_copy(exec, out.geometry, map,
                                  detail::CopyRole::ToExecution);
        stats.input_bytes += 2 * input.rows() * sizeof(int);
        out.q = V::matrix("gpr inverse distances", positions.size(),
                          pairs.extent(0));
        out.spatial = Spatial("gpr pair Cartesian slopes", positions.size(),
                              pairs.extent(0), 3);
        const auto q = out.q;
        const auto spatial = out.spatial;
        const auto vocabulary = pairs;
        const auto fixed = frozen;
        const auto periodic = cell;
        const int nm = moving;
        const double R = cutoff, shell = width;
        Kokkos::View<int, V::memory_space> invalid("gpr descriptor status");
        Kokkos::parallel_for(
            "gpr molecular descriptors",
            Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>(
                exec, {0, 0}, {positions.size(), pairs.extent(0)}),
            DescriptorKernel{xyz, q, spatial, vocabulary, fixed, periodic, nm,
                             R, shell, invalid});
        int status = 0;
        Kokkos::View<int, Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            host_status(&status);
        detail::audited_deep_copy(exec, host_status, invalid,
                                  detail::CopyRole::ToHost);
        exec.fence("gpr molecular descriptor validation");
        stats.output_bytes += sizeof(int);
        if (status)
            throw std::invalid_argument(
                "molecular descriptor has a coincident pair or invalid "
                "periodic image");
        out.witness = input;
        out.indices = channels;
        ++stats.descriptor_builds;
        stats.descriptor_entries += 4 * q.size();
        return true;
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
        !(magnitude > 0.0) || !std::isfinite(constant) || constant < 0.0 ||
        !std::isfinite(nugget) || nugget < 0.0 || !std::isfinite(jitter) ||
        jitter < 0.0)
        throw std::invalid_argument("invalid molecular conditioning inputs");
    const bool same_parameters =
        valid() && sameVector(lengths, s.length_witness) &&
        magnitude == s.hyper.magnitude && constant == s.hyper.energy_constant &&
        nugget == s.nugget && jitter == s.configured_jitter;
    if (same_parameters && identical(rows, s.training.witness) &&
        sameVector(channels, s.training.indices) &&
        sameVector(noise, s.noise_witness)) {
        setTargets(y);
        ++s.stats.reuses;
        const auto parts = s.posterior.objective_parts();
        return parts[0] + .5 * parts[1] +
               .5 * rows.rows() * std::log(2 * std::acos(-1.));
    }
    const Eigen::Index old = s.posterior.rows(), extra = rows.rows() - old;
    const bool prefix =
        same_parameters && extra > 0 &&
        identical(EigenMatrix(rows.topRows(old)), s.training.witness) &&
        sameVector(Eigen::VectorXd(channels.head(old)), s.training.indices) &&
        sameVector(Eigen::VectorXd(noise.head(old)), s.noise_witness);
    if (prefix) {
        DescriptorRows enlarged;
        s.describe(enlarged, rows, channels);
        auto tail = enlarged.rows(s.topology());
        tail.channel =
            Kokkos::subview(enlarged.channel, std::make_pair(old, rows.rows()));
        tail.geometry = Kokkos::subview(enlarged.geometry,
                                        std::make_pair(old, rows.rows()));
        V::matrix cross("gpr append cross", old, extra),
            diagonal("gpr append diagonal", extra, extra);
        kokkos_joint::assemble_rectangular(s.exec,
                                           s.training.rows(s.topology()), tail,
                                           s.pair_index, s.hyper, cross);
        // The relative nugget of the factor scales the new diagonal as it
        // scales the old one; the old rows are unchanged because the nugget
        // equals the factor's (same_parameters).
        kokkos_joint::assemble_training(s.exec, tail, s.pair_index, s.hyper,
                                        nugget, {}, diagonal);
        const auto device_noise = s.upload(noise, "gpr append noise");
        const auto device_targets = s.upload(y, "gpr append targets");
        Kokkos::parallel_for(
            "gpr append diagonal noise",
            Kokkos::RangePolicy<Exec>(s.exec, 0, extra),
            KOKKOS_LAMBDA(const int i) {
                diagonal(i, i) += device_noise(old + i) + jitter;
            });
        // The handle of the old factor is dropped first: should the factor
        // storage have to grow through the host, the old storage is freed.
        // A rejected border leaves that factor in place.
        s.factor.reset();
        const double result =
            s.posterior.append(cross, diagonal, device_targets);
        if (std::isfinite(result)) {
            s.training = std::move(enlarged);
            s.targets = device_targets;
            s.noise = device_noise;
            s.target_witness = y;
            s.noise_witness = noise;
            s.predicted = false;
            s.factor = std::shared_ptr<const KokkosFactor>(new KokkosFactor(
                detail::KokkosDeviceFactor{s.posterior.factor()}));
            ++s.stats.appends;
            return result;
        }
        if (s.posterior.valid())
            s.factor = std::shared_ptr<const KokkosFactor>(new KokkosFactor(
                detail::KokkosDeviceFactor{s.posterior.factor()}));
        if (append_only) return result;
    } else if (append_only)
        return std::numeric_limits<double>::infinity();
    s.factor.reset();
    s.predicted = false;
    s.describe(s.training, rows, channels);
    s.lengths = s.upload(Eigen::VectorXd(lengths.array().square().inverse()),
                         "gpr inverse squared lengths");
    s.hyper = {s.lengths, magnitude, constant};
    s.nugget = nugget;
    s.configured_jitter = jitter;
    s.length_witness = lengths;
    if (!sameVector(s.target_witness, y)) {
        s.targets = s.upload(y, "gpr observation targets");
        s.target_witness = y;
    }
    if (!sameVector(s.noise_witness, noise)) {
        s.noise = s.upload(noise, "gpr observation noise");
        s.noise_witness = noise;
    }
    const auto observations = s.training.rows(s.topology());
    // The covariance is assembled into the factor's storage, which has room
    // for appended rows, and factorized there.
    const std::size_t order = static_cast<std::size_t>(rows.rows());
    const V::matrix covariance =
        s.posterior.reserve(order, Posterior::capacity_for(order));
    kokkos_joint::assemble_training(s.exec, observations, s.pair_index, s.hyper,
                                    nugget, {}, covariance);
    ++s.stats.factorizations;
    const double value =
        s.posterior.condition(covariance, s.targets, s.noise, {}, jitter);
    if (std::isfinite(value))
        s.factor = std::shared_ptr<const KokkosFactor>(
            new KokkosFactor(detail::KokkosDeviceFactor{s.posterior.factor()}));
    return value;
}
bool KokkosMolecularPosterior::canAppend(Eigen::Index geometries,
                                         const Eigen::VectorXd& noise,
                                         const Eigen::VectorXd& lengths,
                                         double magnitude, double constant,
                                         double relative_nugget,
                                         double jitter) const
{
    const auto& s = *impl_;
    return valid() && relative_nugget == s.nugget &&
           geometries > static_cast<Eigen::Index>(s.training.q.extent(0)) &&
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
Eigen::VectorXd KokkosMolecularPosterior::gradient(double differentiable_noise,
                                                   double data_term_scale)
{
    return gradient(differentiable_noise, {}, {}, data_term_scale);
}

Eigen::VectorXd KokkosMolecularPosterior::gradient(
    double differentiable_noise, const std::vector<int>& type_group,
    const std::vector<int>& group_slot, double data_term_scale)
{
    if (!valid())
        throw std::logic_error(
            "gradient requires a conditioned molecular posterior");
    auto& s = *impl_;
    const bool grouped = !type_group.empty();
    if (grouped && type_group.size() != static_cast<std::size_t>(s.types))
        throw std::invalid_argument("one group per pair type is required");
    const int groups = grouped ? static_cast<int>(group_slot.size()) : s.types;
    V::ivector device_group, device_type;
    if (grouped) {
        // A type of each group carries the group's length.
        std::vector<int> group_type(group_slot.size(), -1);
        for (int t = 0; t < s.types; ++t) {
            const int g = type_group[static_cast<std::size_t>(t)];
            if (g < 0 || g >= groups)
                throw std::invalid_argument("pair type group out of range");
            if (group_type[static_cast<std::size_t>(g)] < 0)
                group_type[static_cast<std::size_t>(g)] = t;
        }
        for (const int t: group_type)
            if (t < 0) throw std::invalid_argument("empty pair type group");
        device_group = V::ivector("gpr pair type group", type_group.size());
        device_type = V::ivector("gpr group pair type", group_type.size());
        auto gh = Kokkos::create_mirror_view(device_group);
        auto th = Kokkos::create_mirror_view(device_type);
        for (std::size_t t = 0; t < type_group.size(); ++t)
            gh(t) = type_group[t];
        for (std::size_t g = 0; g < group_type.size(); ++g)
            th(g) = group_type[g];
        detail::audited_deep_copy(s.exec, device_group, gh,
                                  detail::CopyRole::ToExecution);
        detail::audited_deep_copy(s.exec, device_type, th,
                                  detail::CopyRole::ToExecution);
        s.stats.input_bytes +=
            (type_group.size() + group_type.size()) * sizeof(int);
    }
    const auto weight = s.posterior.objective_weight(data_term_scale);
    V::vector gradient("gpr kernel parameter contractions", groups + 2);
    kokkos_joint::contract_kernel_derivatives(
        s.exec, s.training.rows(s.topology()), s.pair_index, s.hyper, s.nugget,
        weight, gradient, V::const_ivector(device_group),
        V::const_ivector(device_type));
    Eigen::VectorXd host;
    detail::to_eigen(gradient, host);
    s.stats.output_bytes += host.size() * sizeof(double);
    Eigen::VectorXd result =
        Eigen::VectorXd::Zero(s.types + 1 + (differentiable_noise > 0.0));
    result(0) = host(0);
    if (grouped) {
        for (int g = 0; g < groups; ++g) {
            const int slot = group_slot[static_cast<std::size_t>(g)];
            if (slot >= s.types)
                throw std::invalid_argument("group slot out of range");
            if (slot >= 0) result(1 + slot) = host(2 + g);
        }
    } else {
        result.segment(1, s.types) = host.tail(s.types);
    }
    if (differentiable_noise > 0.0) {
        const int n = static_cast<int>(s.posterior.rows());
        double trace = 0.0;
        if (n > 0) {
            constexpr int kTile = 256;
            const int n_tiles = (n + kTile - 1) / kTile;
            V::vector tiles(
                Kokkos::view_alloc(s.exec, Kokkos::WithoutInitializing,
                                   "gpr resident noise tiles"),
                static_cast<std::size_t>(n_tiles));
            V::vector scalar_out(
                Kokkos::view_alloc(s.exec, Kokkos::WithoutInitializing,
                                   "gpr resident noise scalar"),
                1);
            Kokkos::parallel_for(
                "gpr resident noise contraction tiles",
                Kokkos::RangePolicy<Exec>(s.exec, 0, n_tiles),
                KOKKOS_LAMBDA(const int t) {
                    const int begin = t * kTile;
                    const int end = (begin + kTile < n) ? (begin + kTile) : n;
                    double sum = 0.0, corr = 0.0;
                    for (int i = begin; i < end; ++i) {
                        const double term = weight(i, i);
                        const double next = sum + term;
                        corr += Kokkos::abs(sum) >= Kokkos::abs(term)
                                    ? (sum - next) + term
                                    : (term - next) + sum;
                        sum = next;
                    }
                    tiles(t) = sum + corr;
                });
            Kokkos::parallel_for(
                "gpr resident noise contraction fold",
                Kokkos::RangePolicy<Exec>(s.exec, 0, 1),
                KOKKOS_LAMBDA(const int) {
                    double sum = 0.0, corr = 0.0;
                    for (int t = 0; t < n_tiles; ++t) {
                        const double term = tiles(t);
                        const double next = sum + term;
                        corr += Kokkos::abs(sum) >= Kokkos::abs(term)
                                    ? (sum - next) + term
                                    : (term - next) + sum;
                        sum = next;
                    }
                    scalar_out(0) = sum + corr;
                });
            Kokkos::View<double, Kokkos::HostSpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                host_trace(&trace);
            detail::audited_deep_copy(s.exec, host_trace,
                                      Kokkos::subview(scalar_out, 0),
                                      detail::CopyRole::ToHost);
            s.exec.fence("gpr resident noise contraction");
        }
        result(result.size() - 1) = differentiable_noise * trace;
        s.stats.output_bytes += sizeof(double);
    }
    return result;
}
void KokkosMolecularPosterior::predict(const EigenMatrix& rows,
                                       const Eigen::VectorXd& channels,
                                       Eigen::VectorXd* mean,
                                       Eigen::VectorXd* variance,
                                       bool stable_variance)
{
    if (!valid())
        throw std::logic_error(
            "prediction requires a conditioned molecular posterior");
    auto& s = *impl_;
    const bool changed = s.describe(s.query, rows, channels);
    // A mean of these rows is kept without its variance; the variance is
    // computed the first time it is asked for. A variance from one mode is
    // not reused for the other.
    const bool want_variance = variance != nullptr;
    if (changed || !s.predicted || (want_variance && !s.predicted_variance) ||
        (want_variance && stable_variance != s.predicted_stable_variance)) {
        s.cross = V::matrix("gpr resident cross covariance", s.posterior.rows(),
                            rows.rows());
        s.prior = V::vector("gpr resident query diagonal", rows.rows());
        kokkos_joint::assemble_rectangular(
            s.exec, s.training.rows(s.topology()), s.query.rows(s.topology()),
            s.pair_index, s.hyper, s.cross);
        kokkos_joint::assemble_diagonal(s.exec, s.query.rows(s.topology()),
                                        s.pair_index, s.hyper, 0.0, {},
                                        s.prior);
        s.posterior.predict(s.cross, s.prior, want_variance,
                            want_variance && stable_variance);
        s.predicted = true;
        s.predicted_variance = want_variance;
        s.predicted_stable_variance = want_variance && stable_variance;
    }
    if (mean) {
        detail::to_eigen(s.posterior.mean(), *mean);
        s.stats.output_bytes += mean->size() * sizeof(double);
    }
    if (variance) {
        detail::to_eigen(s.posterior.variance(), *variance);
        s.stats.output_bytes += variance->size() * sizeof(double);
        if (stable_variance) {
            Eigen::VectorXd signal;
            detail::to_eigen(s.prior, signal);
            s.stats.output_bytes +=
                static_cast<std::size_t>(signal.size()) * sizeof(double);
            requireStableSchurDiagonal(*variance, signal, [&] {
                return s.factor->schurRelativeError();
            });
        }
    }
}
void KokkosMolecularPosterior::setTargets(const Eigen::VectorXd& targets)
{
    auto& s = *impl_;
    if (sameVector(s.target_witness, targets)) return;
    auto device_targets = s.upload(targets, "gpr observation targets");
    s.posterior.set_targets(device_targets);
    s.targets = device_targets;
    s.target_witness = targets;
    s.predicted = false;
}
bool KokkosMolecularPosterior::valid() const noexcept
{
    return impl_->factor && impl_->posterior.valid();
}
double KokkosMolecularPosterior::relativeNugget() const noexcept
{
    return impl_->nugget;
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
    // The factor is the leading block of a larger allocation; each column of
    // it is contiguous on the device.
    const auto factor = impl_->posterior.factor();
    const Eigen::Index order = static_cast<Eigen::Index>(factor.extent(0));
    EigenMatrix result(order, order);
    for (Eigen::Index j = 0; j < order; ++j)
        detail::audited_deep_copy(
            impl_->exec,
            Kokkos::View<double*, Kokkos::HostSpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                result.col(j).data(), static_cast<std::size_t>(order)),
            Kokkos::subview(factor, Kokkos::ALL, static_cast<std::size_t>(j)),
            detail::CopyRole::ToHost);
    impl_->exec.fence("gpr download resident factor");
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
KokkosMolecularStats KokkosMolecularPosterior::stats() const
{
    auto result = impl_->stats;
    result.output_bytes += impl_->transfers.scalar_device_to_host_bytes;
    return result;
}
bool isDeviceAllocationFailure(const std::exception& error) noexcept
{
    return detail::is_device_allocation_failure(error);
}

}  // namespace gpr::linalg
