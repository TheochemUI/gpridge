// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "DeviceAlgebra.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Krylov.h"
#include "Operator.h"
#include "Preconditioner.h"
#include "StationaryGram.h"

#if defined(GPR_LINALG_KOKKOS)
#include <Kokkos_Core.hpp>
#endif

namespace gpr::linalg::linop {

#if !defined(GPR_LINALG_KOKKOS)

bool applyOnKokkosDevice(const SymmetricOperator&, const Eigen::MatrixXd&,
                         Eigen::MatrixXd&)
{
    return false;
}

bool kokkosFillStationaryTile(const StationaryGramOperator&, Eigen::Index,
                              Eigen::Index, Eigen::Index, Eigen::Index,
                              Eigen::MatrixXd&)
{
    return false;
}

bool kokkosSchurUpdate(Eigen::MatrixXd&, const Eigen::MatrixXd&)
{
    return false;
}

bool kokkosPanelFactor(Eigen::MatrixXd&, Eigen::Index, double&)
{
    return false;
}

bool kokkosPanelSubstitute(Eigen::MatrixXd&, const Eigen::MatrixXd&,
                           Eigen::Index, bool)
{
    return false;
}

bool kokkosPartialPivotedCholesky(
    const SymmetricOperator&,
    const std::function<bool(Eigen::Index, double, double)>&, PartialCholesky&)
{
    return false;
}

ResidentCgReport residentConjugateGradientNlml(const SymmetricOperator&,
                                               const Eigen::VectorXd&,
                                               const Eigen::VectorXd&, double,
                                               int)
{
    throw std::logic_error(
        "resident conjugate gradients require the Kokkos backend");
}

MatrixFreePhaseReport residentMatrixFreePhases(const SymmetricOperator&,
                                               const Eigen::VectorXd&,
                                               const Eigen::VectorXd&, double)
{
    throw std::logic_error(
        "resident matrix-free phases require the Kokkos backend");
}

#else

namespace {

[[noreturn]] void noHostFallback(const char* what)
{
    throw std::logic_error(std::string(what) +
                           " has no host fallback on the Kokkos backend");
}

using Exec = Kokkos::DefaultExecutionSpace;
using Mem = typename Exec::memory_space;
using Matrix = Kokkos::View<double**, Kokkos::LayoutLeft, Mem>;
using Vector = Kokkos::View<double*, Mem>;
using Index = Kokkos::View<int*, Mem>;
using detail::TransferCounters;

void ensureKokkos()
{
    if (!Kokkos::is_initialized()) Kokkos::initialize();
}

int asInt(Eigen::Index value, const char* what)
{
    if (value < 0 ||
        static_cast<unsigned long long>(value) >
            static_cast<unsigned long long>(std::numeric_limits<int>::max()))
        throw std::overflow_error(std::string(what) +
                                  " exceeds the device index range");
    return static_cast<int>(value);
}

thread_local TransferCounters* active_phase = nullptr;

void countBulk(TransferCounters* counters, bool to_device)
{
    auto hit = [&](TransferCounters* slot) {
        if (slot == nullptr) return;
        if (to_device)
            ++slot->bulk_host_to_device;
        else
            ++slot->bulk_device_to_host;
    };
    hit(counters);
    if (active_phase != counters) hit(active_phase);
}

Matrix uploadMatrix(const Eigen::MatrixXd& src, TransferCounters* counters,
                    const char* label)
{
    const int rows = asInt(src.rows(), label);
    const int cols = asInt(src.cols(), label);
    Matrix device(std::string(label), static_cast<std::size_t>(rows),
                  static_cast<std::size_t>(cols));
    auto host = Kokkos::create_mirror_view(device);
    for (int j = 0; j < cols; ++j)
        for (int i = 0; i < rows; ++i)
            host(i, j) = src(i, j);
    Kokkos::deep_copy(device, host);
    if (src.size() != 0) countBulk(counters, true);
    return device;
}

Vector uploadVector(const Eigen::VectorXd& src, TransferCounters* counters,
                    const char* label)
{
    const int n = asInt(src.size(), label);
    Vector device(std::string(label), static_cast<std::size_t>(n));
    auto host = Kokkos::create_mirror_view(device);
    for (int i = 0; i < n; ++i)
        host(i) = src(i);
    Kokkos::deep_copy(device, host);
    if (n != 0) countBulk(counters, true);
    return device;
}

Eigen::MatrixXd downloadMatrix(const Matrix& device, TransferCounters* counters)
{
    const int rows = static_cast<int>(device.extent(0));
    const int cols = static_cast<int>(device.extent(1));
    auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, device);
    Eigen::MatrixXd out(rows, cols);
    for (int j = 0; j < cols; ++j)
        for (int i = 0; i < rows; ++i)
            out(i, j) = host(i, j);
    if (out.size() != 0) countBulk(counters, false);
    return out;
}

Eigen::VectorXd downloadVector(const Vector& device, TransferCounters* counters)
{
    const int n = static_cast<int>(device.extent(0));
    auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, device);
    Eigen::VectorXd out(n);
    for (int i = 0; i < n; ++i)
        out(i) = host(i);
    if (n != 0) countBulk(counters, false);
    return out;
}

double downloadScalar(const Vector& device, TransferCounters* counters)
{
    auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, device);
    if (counters != nullptr)
        counters->scalar_device_to_host_bytes += sizeof(double);
    if (active_phase != nullptr && active_phase != counters)
        active_phase->scalar_device_to_host_bytes += sizeof(double);
    return host(0);
}

enum class Kind {
    Dense,
    Stationary,
    Sum,
    Scale,
    Hadamard,
    Kronecker,
    Shift,
    Permute
};

struct Node {
    Kind kind = Kind::Dense;
    Matrix A;
    Vector diag;
    Vector rank;
    Vector metric;
    Index permutation;
    double variance = 1.0;
    double length = 1.0;
    double scale = 1.0;
    int gram = 0;
    int dim = 0;
    int tile = 1;
    std::vector<Node> kids;
};

int orderOf(const Node& node)
{
    if (node.kind == Kind::Stationary) {
        const int points = static_cast<int>(node.A.extent(0));
        return node.gram == 0 ? points : points * (1 + node.dim);
    }
    if (node.kind == Kind::Kronecker)
        return orderOf(node.kids[0]) * orderOf(node.kids[1]);
    if (node.kind == Kind::Dense) return static_cast<int>(node.A.extent(0));
    if (!node.kids.empty()) return orderOf(node.kids[0]);
    return static_cast<int>(node.diag.extent(0));
}

int entries(int rows, int cols)
{
    const long long count =
        static_cast<long long>(rows) * static_cast<long long>(cols);
    if (count > std::numeric_limits<int>::max())
        throw std::overflow_error("device view exceeds the index range");
    return static_cast<int>(count);
}

void zeroMatrix(const Matrix& M)
{
    const int rows = static_cast<int>(M.extent(0));
    const int cols = static_cast<int>(M.extent(1));
    const int n = entries(rows, cols);
    if (n == 0) return;
    Kokkos::parallel_for(
        "zero", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(const int t) {
            const int j = t / rows;
            const int i = t - j * rows;
            M(i, j) = 0.0;
        });
}

void applyNode(const Node& node, const Matrix& X, Matrix& Y);
void applyPermute(const Node& node, const Matrix& X, Matrix& Y);

void applyDense(const Node& node, const Matrix& X, Matrix& Y)
{
    const int n = static_cast<int>(node.A.extent(0));
    const int m = static_cast<int>(X.extent(1));
    auto A = node.A;
    const int work = entries(n, m);
    Kokkos::parallel_for(
        "dense", Kokkos::RangePolicy<Exec>(0, work),
        KOKKOS_LAMBDA(const int t) {
            const int c = t / n;
            const int i = t - c * n;
            double sum = 0.0;
            for (int j = 0; j < n; ++j)
                sum += A(i, j) * X(j, c);
            Y(i, c) = sum;
        });
}

void applyStationary(const Node& node, const Matrix& X, Matrix& Y)
{
    const int n = orderOf(node);
    const int m = static_cast<int>(X.extent(1));
    const int points = static_cast<int>(node.A.extent(0));
    const int dim = node.dim;
    const int joint = node.gram;
    const double variance = node.variance;
    const double inv_l2 = 1.0 / (node.length * node.length);
    auto points_view = node.A;
    auto metric = node.metric;
    const bool ard = metric.extent(0) == static_cast<std::size_t>(dim);
    zeroMatrix(Y);
    Matrix scratch("stationary-tile", static_cast<std::size_t>(node.tile),
                   static_cast<std::size_t>(n));
    for (int i0 = 0; i0 < n; i0 += node.tile) {
        const int rows = std::min(node.tile, n - i0);
        const int fill = entries(rows, n);
        Kokkos::parallel_for(
            "stationary-fill", Kokkos::RangePolicy<Exec>(0, fill),
            KOKKOS_LAMBDA(const int t) {
                const int j = t / rows;
                const int r = t - j * rows;
                const int left = i0 + r;
                const int left_block = joint != 0 ? left / points : 0;
                const int right_block = joint != 0 ? j / points : 0;
                const int pa = joint != 0 ? left - left_block * points : left;
                const int pb = joint != 0 ? j - right_block * points : j;
                const int ca = joint != 0 ? left_block - 1 : -1;
                const int cb = joint != 0 ? right_block - 1 : -1;
                double squared = 0.0;
                for (int c = 0; c < dim; ++c) {
                    const double delta =
                        points_view(pa, c) - points_view(pb, c);
                    const double inv = ard ? metric(c) : inv_l2;
                    squared += delta * delta * inv;
                }
                const double value = variance * Kokkos::exp(-0.5 * squared);
                const double slope = -0.5 * value;
                const double curvature = 0.25 * value;
                const double left_delta =
                    ca < 0 ? 0.0 : points_view(pa, ca) - points_view(pb, ca);
                const double right_delta =
                    cb < 0 ? 0.0 : points_view(pa, cb) - points_view(pb, cb);
                const double tangent = ca < 0 || cb < 0 || ca != cb ? 0.0 : 1.0;
                const double inv_a =
                    ca < 0 ? inv_l2 : (ard ? metric(ca) : inv_l2);
                const double inv_b =
                    cb < 0 ? inv_l2 : (ard ? metric(cb) : inv_l2);
                double entry = value;
                if (ca < 0 && cb >= 0)
                    entry = -2.0 * inv_b * right_delta * slope;
                else if (cb < 0 && ca >= 0)
                    entry = 2.0 * inv_a * left_delta * slope;
                else if (ca >= 0 && cb >= 0)
                    entry = -4.0 * inv_a * inv_b * left_delta * right_delta *
                                curvature -
                            2.0 * inv_a * tangent * slope;
                scratch(r, j) = entry;
            });
        const int gemv = entries(rows, m);
        Kokkos::parallel_for(
            "stationary-gemv", Kokkos::RangePolicy<Exec>(0, gemv),
            KOKKOS_LAMBDA(const int t) {
                const int c = t / rows;
                const int r = t - c * rows;
                double sum = 0.0;
                for (int j = 0; j < n; ++j)
                    sum += scratch(r, j) * X(j, c);
                Y(i0 + r, c) = sum;
            });
    }
}

void applyShift(const Node& node, const Matrix& X, Matrix& Y)
{
    applyNode(node.kids[0], X, Y);
    const int n = static_cast<int>(X.extent(0));
    const int m = static_cast<int>(X.extent(1));
    auto diag = node.diag;
    auto rank = node.rank;
    Vector coeff;
    const bool ranked = rank.extent(0) != 0;
    if (ranked) {
        coeff = Vector("shift-coeff", static_cast<std::size_t>(m));
        for (int c = 0; c < m; ++c) {
            auto dest = Kokkos::subview(coeff, c);
            Kokkos::parallel_reduce(
                "shift-dot", Kokkos::RangePolicy<Exec>(0, n),
                KOKKOS_LAMBDA(const int i, double& acc) {
                    acc += rank(i) * X(i, c);
                },
                dest);
        }
    }
    const int work = entries(n, m);
    Kokkos::parallel_for(
        "shift-axpy", Kokkos::RangePolicy<Exec>(0, work),
        KOKKOS_LAMBDA(const int t) {
            const int c = t / n;
            const int i = t - c * n;
            Y(i, c) += diag(i) * X(i, c);
            if (rank.extent(0) != 0) Y(i, c) += rank(i) * coeff(c);
        });
}

void applyHadamard(const Node& node, const Matrix& X, Matrix& Y)
{
    const Node* left = &node.kids[0];
    const Node* right = &node.kids[1];
    double scale = 1.0;
    while (left->kind == Kind::Scale) {
        scale *= left->scale;
        left = &left->kids[0];
    }
    while (right->kind == Kind::Scale) {
        scale *= right->scale;
        right = &right->kids[0];
    }
    const int n = orderOf(*left);
    const int m = static_cast<int>(X.extent(1));
    const int work = entries(n, m);
    if (left->kind == Kind::Dense && right->kind == Kind::Dense) {
        auto A = left->A;
        auto B = right->A;
        Kokkos::parallel_for(
            "hadamard-dense", Kokkos::RangePolicy<Exec>(0, work),
            KOKKOS_LAMBDA(const int t) {
                const int c = t / n;
                const int i = t - c * n;
                double sum = 0.0;
                for (int j = 0; j < n; ++j)
                    sum += scale * A(i, j) * B(i, j) * X(j, c);
                Y(i, c) = sum;
            });
        return;
    }
    if (left->kind != Kind::Stationary || right->kind != Kind::Stationary ||
        left->gram != 0 || right->gram != 0 || left->dim != right->dim)
        noHostFallback("Hadamard of this operator tree");
    auto Lp = left->A;
    auto Rp = right->A;
    const double lv = left->variance;
    const double rv = right->variance;
    const double li = 1.0 / (left->length * left->length);
    const double ri = 1.0 / (right->length * right->length);
    const int dim = left->dim;
    Kokkos::parallel_for(
        "hadamard-se", Kokkos::RangePolicy<Exec>(0, work),
        KOKKOS_LAMBDA(const int t) {
            const int c = t / n;
            const int i = t - c * n;
            double sum = 0.0;
            for (int j = 0; j < n; ++j) {
                double sl = 0.0;
                double sr = 0.0;
                for (int d = 0; d < dim; ++d) {
                    const double dl = Lp(i, d) - Lp(j, d);
                    const double dr = Rp(i, d) - Rp(j, d);
                    sl += dl * dl;
                    sr += dr * dr;
                }
                const double kl = lv * Kokkos::exp(-0.5 * li * sl);
                const double kr = rv * Kokkos::exp(-0.5 * ri * sr);
                sum += scale * kl * kr * X(j, c);
            }
            Y(i, c) = sum;
        });
}

void applyKronecker(const Node& node, const Matrix& X, Matrix& Y)
{
    const int n = orderOf(node.kids[0]);
    const int m = orderOf(node.kids[1]);
    const int rhs = static_cast<int>(X.extent(1));
    const int block_n = entries(m, n);
    for (int col = 0; col < rhs; ++col) {
        Matrix block("kron-block", static_cast<std::size_t>(m),
                     static_cast<std::size_t>(n));
        auto column = Kokkos::subview(X, Kokkos::ALL, col);
        Kokkos::parallel_for(
            "kron-load", Kokkos::RangePolicy<Exec>(0, block_n),
            KOKKOS_LAMBDA(const int t) {
                const int j = t / m;
                const int i = t - j * m;
                block(i, j) = column(j * m + i);
            });
        Matrix bx("kron-bx", static_cast<std::size_t>(m),
                  static_cast<std::size_t>(n));
        applyNode(node.kids[1], block, bx);
        Matrix bt("kron-bt", static_cast<std::size_t>(n),
                  static_cast<std::size_t>(m));
        Kokkos::parallel_for(
            "kron-transpose", Kokkos::RangePolicy<Exec>(0, block_n),
            KOKKOS_LAMBDA(const int t) {
                const int j = t / m;
                const int i = t - j * m;
                bt(j, i) = bx(i, j);
            });
        Matrix axt("kron-axt", static_cast<std::size_t>(n),
                   static_cast<std::size_t>(m));
        applyNode(node.kids[0], bt, axt);
        auto out = Kokkos::subview(Y, Kokkos::ALL, col);
        Kokkos::parallel_for(
            "kron-store", Kokkos::RangePolicy<Exec>(0, block_n),
            KOKKOS_LAMBDA(const int t) {
                const int j = t / m;
                const int i = t - j * m;
                out(j * m + i) = axt(j, i);
            });
    }
}

void applyNode(const Node& node, const Matrix& X, Matrix& Y)
{
    switch (node.kind) {
        case Kind::Dense:
            applyDense(node, X, Y);
            break;
        case Kind::Stationary:
            applyStationary(node, X, Y);
            break;
        case Kind::Sum: {
            applyNode(node.kids[0], X, Y);
            Matrix extra("sum-extra", Y.extent(0), Y.extent(1));
            const int n = static_cast<int>(Y.extent(0));
            const int m = static_cast<int>(Y.extent(1));
            const int work = entries(n, m);
            for (std::size_t i = 1; i < node.kids.size(); ++i) {
                applyNode(node.kids[i], X, extra);
                Kokkos::parallel_for(
                    "sum-add", Kokkos::RangePolicy<Exec>(0, work),
                    KOKKOS_LAMBDA(const int t) {
                        const int c = t / n;
                        const int r = t - c * n;
                        Y(r, c) += extra(r, c);
                    });
            }
            break;
        }
        case Kind::Scale: {
            applyNode(node.kids[0], X, Y);
            const double scale = node.scale;
            const int n = static_cast<int>(Y.extent(0));
            const int m = static_cast<int>(Y.extent(1));
            const int work = entries(n, m);
            Kokkos::parallel_for(
                "scale", Kokkos::RangePolicy<Exec>(0, work),
                KOKKOS_LAMBDA(const int t) {
                    const int c = t / n;
                    const int r = t - c * n;
                    Y(r, c) *= scale;
                });
            break;
        }
        case Kind::Hadamard:
            applyHadamard(node, X, Y);
            break;
        case Kind::Kronecker:
            applyKronecker(node, X, Y);
            break;
        case Kind::Shift:
            applyShift(node, X, Y);
            break;
        case Kind::Permute:
            applyPermute(node, X, Y);
            break;
    }
}

void applyPermute(const Node& node, const Matrix& X, Matrix& Y)
{
    const int n = orderOf(node.kids[0]);
    const int m = static_cast<int>(X.extent(1));
    auto map = node.permutation;
    Matrix original("perm-in", static_cast<std::size_t>(n),
                    static_cast<std::size_t>(m));
    const int work = entries(n, m);
    Kokkos::parallel_for(
        "perm-scatter", Kokkos::RangePolicy<Exec>(0, work),
        KOKKOS_LAMBDA(const int t) {
            const int c = t / n;
            const int i = t - c * n;
            original(map(i), c) = X(i, c);
        });
    Matrix image("perm-image", static_cast<std::size_t>(n),
                 static_cast<std::size_t>(m));
    applyNode(node.kids[0], original, image);
    Kokkos::parallel_for(
        "perm-gather", Kokkos::RangePolicy<Exec>(0, work),
        KOKKOS_LAMBDA(const int t) {
            const int c = t / n;
            const int i = t - c * n;
            Y(i, c) = image(map(i), c);
        });
}

Node buildNode(const SymmetricOperator& op, TransferCounters* counters)
{
    if (dynamic_cast<const CallbackOperator*>(&op) != nullptr)
        noHostFallback("CallbackOperator");
    if (const auto* dense = dynamic_cast<const DenseOperator*>(&op)) {
        Node node;
        node.kind = Kind::Dense;
        node.A = uploadMatrix(dense->matrix(), counters, "dense");
        return node;
    }
    if (const auto* gram = dynamic_cast<const StationaryGramOperator*>(&op)) {
        Node node;
        node.kind = Kind::Stationary;
        node.A = uploadMatrix(gram->points(), counters, "points");
        node.variance = gram->variance();
        node.length = gram->length();
        if (!gram->isotropic()) {
            Eigen::VectorXd inv(gram->lengths().size());
            for (Eigen::Index c = 0; c < inv.size(); ++c) {
                const double length = gram->lengths()(c);
                inv(c) = 1.0 / (length * length);
            }
            node.metric = uploadVector(inv, counters, "ard");
        }
        node.gram = gram->kind() == GramKind::EnergyGradient ? 1 : 0;
        node.dim = asInt(gram->points().cols(), "stationary dimension");
        const int n = asInt(gram->order(), "stationary order");
        const auto width = static_cast<std::uint64_t>(n) * sizeof(double);
        const int tile =
            width == 0
                ? 1
                : static_cast<int>(std::min<std::uint64_t>(
                      static_cast<std::uint64_t>(n),
                      std::max<std::uint64_t>(1, gram->tileBudget() / width)));
        node.tile = std::max(tile, 1);
        return node;
    }
    if (const auto* permuted = dynamic_cast<const PermutedOperator*>(&op)) {
        Node node;
        node.kind = Kind::Permute;
        node.kids.push_back(buildNode(permuted->base(), counters));
        const int n = asInt(permuted->order(), "permutation");
        node.permutation =
            Index(std::string("perm"), static_cast<std::size_t>(n));
        auto host = Kokkos::create_mirror_view(node.permutation);
        for (int i = 0; i < n; ++i)
            host(i) = static_cast<int>(
                permuted->permutation()[static_cast<std::size_t>(i)]);
        Kokkos::deep_copy(node.permutation, host);
        if (n != 0) countBulk(counters, true);
        return node;
    }
    if (const auto* shifted = dynamic_cast<const ShiftedOperator*>(&op)) {
        Node node;
        node.kind = Kind::Shift;
        node.kids.push_back(buildNode(shifted->base(), counters));
        node.diag =
            uploadVector(shifted->addedDiagonal(), counters, "shift-diag");
        if (shifted->rankOne().size() != 0)
            node.rank =
                uploadVector(shifted->rankOne(), counters, "shift-rank");
        return node;
    }
    if (const auto* sum = dynamic_cast<const SumOperator*>(&op)) {
        Node node;
        node.kind = Kind::Sum;
        for (const auto& term: sum->terms())
            node.kids.push_back(buildNode(*term, counters));
        return node;
    }
    if (const auto* scale = dynamic_cast<const ScaleOperator*>(&op)) {
        Node node;
        node.kind = Kind::Scale;
        node.scale = scale->scale();
        node.kids.push_back(buildNode(scale->term(), counters));
        return node;
    }
    if (const auto* hadamard = dynamic_cast<const HadamardOperator*>(&op)) {
        Node node;
        node.kind = Kind::Hadamard;
        node.kids.push_back(buildNode(hadamard->left(), counters));
        node.kids.push_back(buildNode(hadamard->right(), counters));
        return node;
    }
    if (const auto* kronecker = dynamic_cast<const KroneckerOperator*>(&op)) {
        Node node;
        node.kind = Kind::Kronecker;
        node.kids.push_back(buildNode(kronecker->left(), counters));
        node.kids.push_back(buildNode(kronecker->right(), counters));
        return node;
    }
    noHostFallback("this symmetric operator");
}

Matrix makeMatrix(int rows, int cols, const char* label)
{
    return Matrix(std::string(label), static_cast<std::size_t>(rows),
                  static_cast<std::size_t>(cols));
}

Vector makeVector(int n, const char* label)
{
    return Vector(std::string(label), static_cast<std::size_t>(n));
}

template <class MatrixView>
KOKKOS_INLINE_FUNCTION void jacobiEigen(MatrixView A, MatrixView V, int k)
{
    for (int sweep = 0; sweep < 32; ++sweep) {
        for (int p = 0; p < k; ++p) {
            for (int q = p + 1; q < k; ++q) {
                const double apq = A(p, q);
                const double app = A(p, p);
                const double aqq = A(q, q);
                if (Kokkos::abs(apq) <=
                    1e-15 * (Kokkos::abs(app) + Kokkos::abs(aqq) + 1.0))
                    continue;
                const double tau = (aqq - app) / (2.0 * apq);
                const double root = Kokkos::sqrt(1.0 + tau * tau);
                const double t =
                    tau >= 0.0 ? 1.0 / (tau + root) : -1.0 / (-tau + root);
                const double c = 1.0 / Kokkos::sqrt(1.0 + t * t);
                const double s = t * c;
                A(p, q) = 0.0;
                A(q, p) = 0.0;
                A(p, p) = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                A(q, q) = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                for (int r = 0; r < k; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A(r, p);
                    const double arq = A(r, q);
                    const double next_p = c * arp - s * arq;
                    const double next_q = s * arp + c * arq;
                    A(r, p) = next_p;
                    A(p, r) = next_p;
                    A(r, q) = next_q;
                    A(q, r) = next_q;
                }
                for (int r = 0; r < k; ++r) {
                    const double vip = V(r, p);
                    const double viq = V(r, q);
                    V(r, p) = c * vip - s * viq;
                    V(r, q) = s * vip + c * viq;
                }
            }
        }
    }
}

template <class MatrixView, class VectorView>
KOKKOS_INLINE_FUNCTION void jacobiFirstRow(MatrixView A, VectorView first,
                                           int k)
{
    for (int sweep = 0; sweep < 32; ++sweep) {
        for (int p = 0; p < k; ++p) {
            for (int q = p + 1; q < k; ++q) {
                const double apq = A(p, q);
                const double app = A(p, p);
                const double aqq = A(q, q);
                if (Kokkos::abs(apq) <=
                    1e-15 * (Kokkos::abs(app) + Kokkos::abs(aqq) + 1.0))
                    continue;
                const double tau = (aqq - app) / (2.0 * apq);
                const double root = Kokkos::sqrt(1.0 + tau * tau);
                const double t =
                    tau >= 0.0 ? 1.0 / (tau + root) : -1.0 / (-tau + root);
                const double c = 1.0 / Kokkos::sqrt(1.0 + t * t);
                const double s = t * c;
                A(p, q) = 0.0;
                A(q, p) = 0.0;
                A(p, p) = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                A(q, q) = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                for (int r = 0; r < k; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A(r, p);
                    const double arq = A(r, q);
                    const double next_p = c * arp - s * arq;
                    const double next_q = s * arp + c * arq;
                    A(r, p) = next_p;
                    A(p, r) = next_p;
                    A(r, q) = next_q;
                    A(q, r) = next_q;
                }
                const double vip = first(p);
                const double viq = first(q);
                first(p) = c * vip - s * viq;
                first(q) = s * vip + c * viq;
            }
        }
    }
}

struct CgBuffers {
    Matrix X;
    Vector residual;
    Vector initial_rz;
    Index alive;
    Index nstep;
    Index nupdate;
    Matrix alpha_hist;
    Matrix beta_hist;
    int steps = 0;
};

void applyPreconditioner(const Vector& shift, const Matrix& factor,
                         const Matrix& chol, const Matrix& R, Matrix& Z)
{
    const int n = static_cast<int>(R.extent(0));
    const int m = static_cast<int>(R.extent(1));
    const int r =
        factor.extent(1) == 0 ? 0 : static_cast<int>(factor.extent(1));
    const int nm = entries(n, m);
    Kokkos::parallel_for(
        "cg-diag", Kokkos::RangePolicy<Exec>(0, nm),
        KOKKOS_LAMBDA(const int t) {
            const int c = t / n;
            const int i = t - c * n;
            Z(i, c) = R(i, c) / shift(i);
        });
    if (r == 0) return;
    Matrix rhs("woodbury-rhs", static_cast<std::size_t>(r),
               static_cast<std::size_t>(m));
    for (int c = 0; c < m; ++c) {
        for (int j = 0; j < r; ++j) {
            auto dest = Kokkos::subview(rhs, j, c);
            Kokkos::parallel_reduce(
                "woodbury-dot", Kokkos::RangePolicy<Exec>(0, n),
                KOKKOS_LAMBDA(const int i, double& acc) {
                    acc += factor(i, j) * Z(i, c);
                },
                dest);
        }
    }
    auto lower = chol;
    Kokkos::parallel_for(
        "woodbury-triangular", Kokkos::RangePolicy<Exec>(0, 1),
        KOKKOS_LAMBDA(const int) {
            for (int c = 0; c < m; ++c) {
                for (int j = 0; j < r; ++j) {
                    double sum = rhs(j, c);
                    for (int k = 0; k < j; ++k)
                        sum -= lower(j, k) * rhs(k, c);
                    rhs(j, c) = sum / lower(j, j);
                }
                for (int j = r - 1; j >= 0; --j) {
                    double sum = rhs(j, c);
                    for (int k = j + 1; k < r; ++k)
                        sum -= lower(k, j) * rhs(k, c);
                    rhs(j, c) = sum / lower(j, j);
                }
            }
        });
    Kokkos::parallel_for(
        "woodbury-update", Kokkos::RangePolicy<Exec>(0, nm),
        KOKKOS_LAMBDA(const int t) {
            const int c = t / n;
            const int i = t - c * n;
            double correction = 0.0;
            for (int j = 0; j < r; ++j)
                correction += factor(i, j) * rhs(j, c);
            Z(i, c) -= correction / shift(i);
        });
}

void conjugateGradients(const Node& op, const Vector& shift,
                        const Matrix& factor, const Matrix& chol,
                        const Matrix& B, const Vector& tolerance, int steps,
                        CgBuffers& out)
{
    const int n = static_cast<int>(B.extent(0));
    const int m = static_cast<int>(B.extent(1));
    out.steps = steps;
    out.X = makeMatrix(n, m, "cg-x");
    Matrix R = makeMatrix(n, m, "cg-r");
    Matrix Z = makeMatrix(n, m, "cg-z");
    Matrix D = makeMatrix(n, m, "cg-d");
    Matrix KD = makeMatrix(n, m, "cg-kd");
    zeroMatrix(out.X);
    const int nm = entries(n, m);
    Kokkos::parallel_for(
        "cg-copy-r", Kokkos::RangePolicy<Exec>(0, nm),
        KOKKOS_LAMBDA(const int t) {
            const int c = t / n;
            const int i = t - c * n;
            R(i, c) = B(i, c);
        });
    applyPreconditioner(shift, factor, chol, R, Z);
    Kokkos::parallel_for(
        "cg-direction0", Kokkos::RangePolicy<Exec>(0, nm),
        KOKKOS_LAMBDA(const int t) {
            const int c = t / n;
            const int i = t - c * n;
            D(i, c) = Z(i, c);
        });
    Vector rz = makeVector(m, "cg-rz");
    out.residual = makeVector(m, "cg-residual");
    out.initial_rz = makeVector(m, "cg-rz0");
    out.alive = Index("cg-alive", static_cast<std::size_t>(m));
    out.nstep = Index("cg-nstep", static_cast<std::size_t>(m));
    out.nupdate = Index("cg-nupdate", static_cast<std::size_t>(m));
    out.alpha_hist = makeMatrix(std::max(steps, 1), m, "cg-alpha-hist");
    out.beta_hist = makeMatrix(std::max(steps, 1), m, "cg-beta-hist");
    zeroMatrix(out.alpha_hist);
    zeroMatrix(out.beta_hist);
    for (int c = 0; c < m; ++c) {
        auto dest = Kokkos::subview(rz, c);
        Kokkos::parallel_reduce(
            "cg-rz0", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i, double& acc) {
                acc += R(i, c) * Z(i, c);
            },
            dest);
        auto norm = Kokkos::subview(out.residual, c);
        Kokkos::parallel_reduce(
            "cg-norm0", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i, double& acc) {
                acc += R(i, c) * R(i, c);
            },
            norm);
    }
    auto tol = tolerance;
    Kokkos::parallel_for(
        "cg-alive0", Kokkos::RangePolicy<Exec>(0, m),
        KOKKOS_LAMBDA(const int c) {
            out.initial_rz(c) = rz(c);
            out.residual(c) = Kokkos::sqrt(out.residual(c));
            out.alive(c) = out.residual(c) > tol(c) ? 1 : 0;
            out.nstep(c) = 0;
            out.nupdate(c) = 0;
        });
    auto X = out.X;
    auto alive = out.alive;
    auto nstep = out.nstep;
    auto nupdate = out.nupdate;
    auto alpha_hist = out.alpha_hist;
    auto beta_hist = out.beta_hist;
    auto residual = out.residual;
    for (int it = 0; it < steps; ++it) {
        applyNode(op, D, KD);
        Vector curv = makeVector(m, "cg-curv");
        for (int c = 0; c < m; ++c) {
            auto dest = Kokkos::subview(curv, c);
            Kokkos::parallel_reduce(
                "cg-curvature", Kokkos::RangePolicy<Exec>(0, n),
                KOKKOS_LAMBDA(const int i, double& acc) {
                    acc += D(i, c) * KD(i, c);
                },
                dest);
        }
        Vector alpha = makeVector(m, "cg-alpha");
        Kokkos::parallel_for(
            "cg-step", Kokkos::RangePolicy<Exec>(0, m),
            KOKKOS_LAMBDA(const int c) {
                alpha(c) = 0.0;
                if (alive(c) == 0) return;
                if (!(curv(c) > 0.0)) {
                    alive(c) = 0;
                    residual(c) = Kokkos::exp(1e3);
                    return;
                }
                alpha(c) = rz(c) / curv(c);
                alpha_hist(nstep(c), c) = alpha(c);
                nstep(c) += 1;
            });
        Kokkos::parallel_for(
            "cg-update", Kokkos::RangePolicy<Exec>(0, nm),
            KOKKOS_LAMBDA(const int t) {
                const int c = t / n;
                const int i = t - c * n;
                X(i, c) += alpha(c) * D(i, c);
                R(i, c) -= alpha(c) * KD(i, c);
            });
        Vector squared = makeVector(m, "cg-sq");
        for (int c = 0; c < m; ++c) {
            auto dest = Kokkos::subview(squared, c);
            Kokkos::parallel_reduce(
                "cg-norm", Kokkos::RangePolicy<Exec>(0, n),
                KOKKOS_LAMBDA(const int i, double& acc) {
                    acc += R(i, c) * R(i, c);
                },
                dest);
        }
        applyPreconditioner(shift, factor, chol, R, Z);
        Vector rz_new = makeVector(m, "cg-rz-new");
        for (int c = 0; c < m; ++c) {
            auto dest = Kokkos::subview(rz_new, c);
            Kokkos::parallel_reduce(
                "cg-rz", Kokkos::RangePolicy<Exec>(0, n),
                KOKKOS_LAMBDA(const int i, double& acc) {
                    acc += R(i, c) * Z(i, c);
                },
                dest);
        }
        Vector beta = makeVector(m, "cg-beta");
        Kokkos::parallel_for(
            "cg-beta", Kokkos::RangePolicy<Exec>(0, m),
            KOKKOS_LAMBDA(const int c) {
                beta(c) = 0.0;
                if (alive(c) == 0) return;
                residual(c) = Kokkos::sqrt(squared(c));
                if (!(residual(c) > tol(c))) {
                    alive(c) = 0;
                    return;
                }
                if (rz(c) == 0.0) {
                    alive(c) = 0;
                    residual(c) = Kokkos::exp(1e3);
                    return;
                }
                beta(c) = rz_new(c) / rz(c);
                beta_hist(nupdate(c), c) = beta(c);
                nupdate(c) += 1;
                rz(c) = rz_new(c);
            });
        Kokkos::parallel_for(
            "cg-direction", Kokkos::RangePolicy<Exec>(0, nm),
            KOKKOS_LAMBDA(const int t) {
                const int c = t / n;
                const int i = t - c * n;
                if (alive(c) != 0) D(i, c) = Z(i, c) + beta(c) * D(i, c);
            });
    }
}

void quadratureFromCg(const CgBuffers& cg, Vector& log_value,
                      Vector& log_squared, Index& overflow)
{
    const int m = static_cast<int>(cg.residual.extent(0));
    log_value = makeVector(m, "cg-log");
    log_squared = makeVector(m, "cg-log2");
    overflow = Index("cg-overflow", static_cast<std::size_t>(m));
    const int cap = std::max(cg.steps, 1);
    // The tridiagonal is the CG step count, not the Gram order. Gauss
    // quadrature uses only its eigenvalues and the first row of V.
    Matrix A = makeMatrix(cap, cap, "quad-A");
    Vector first = makeVector(cap, "quad-first");
    auto alpha_hist = cg.alpha_hist;
    auto beta_hist = cg.beta_hist;
    auto nstep = cg.nstep;
    auto nupdate = cg.nupdate;
    auto initial = cg.initial_rz;
    for (int c = 0; c < m; ++c) {
        Kokkos::parallel_for(
            "cg-quadrature", Kokkos::RangePolicy<Exec>(0, 1),
            KOKKOS_LAMBDA(const int) {
                const int k = nstep(c);
                overflow(c) = 0;
                if (k <= 0 || nupdate(c) < k - 1 || k > cap) {
                    overflow(c) = k;
                    log_value(c) = Kokkos::nan("");
                    log_squared(c) = Kokkos::nan("");
                    return;
                }
                const int limit = static_cast<int>(A.extent(0));
                for (int i = 0; i < limit; ++i) {
                    first(i) = i == 0 ? 1.0 : 0.0;
                    for (int j = 0; j < limit; ++j)
                        A(i, j) = 0.0;
                }
                for (int i = 0; i < k; ++i) {
                    const double a = alpha_hist(i, c);
                    A(i, i) = 1.0 / a;
                    if (i > 0)
                        A(i, i) += beta_hist(i - 1, c) / alpha_hist(i - 1, c);
                    if (i + 1 < k) {
                        const double off = Kokkos::sqrt(beta_hist(i, c)) / a;
                        A(i, i + 1) = off;
                        A(i + 1, i) = off;
                    }
                }
                jacobiFirstRow(A, first, k);
                double log_sum = 0.0;
                double log2_sum = 0.0;
                for (int i = 0; i < k; ++i) {
                    const double eig = A(i, i);
                    if (!(eig > 0.0)) {
                        log_value(c) = Kokkos::nan("");
                        log_squared(c) = Kokkos::nan("");
                        return;
                    }
                    const double l = Kokkos::log(eig);
                    const double weight = first(i) * first(i);
                    log_sum += weight * l;
                    log2_sum += weight * l * l;
                }
                log_value(c) = initial(c) * log_sum;
                log_squared(c) = initial(c) * log2_sum;
            });
    }
}

void lanczosLogDet(const Node& op, int n, const Vector& dest)
{
    // Reorthogonalised Lanczos. The log determinant is the sum of the logs
    // of the tridiagonal eigenvalues. The Gram order is not capped: the
    // production solver's quadrature uses the CG coefficients instead.
    Matrix Q = makeMatrix(n, n, "lanczos-q");
    Vector alpha = makeVector(n, "lanczos-alpha");
    Vector beta = makeVector(n, "lanczos-beta");
    Vector v = makeVector(n, "lanczos-v");
    Vector scratch = makeVector(1, "lanczos-scratch");
    zeroMatrix(Q);
    Kokkos::parallel_for(
        "lanczos-start", Kokkos::RangePolicy<Exec>(0, n),
        KOKKOS_LAMBDA(const int i) { Q(i, 0) = Kokkos::sin(double(i) + 1.0); });
    {
        auto norm = Kokkos::subview(scratch, 0);
        Kokkos::parallel_reduce(
            "lanczos-norm", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i, double& acc) {
                acc += Q(i, 0) * Q(i, 0);
            },
            norm);
    }
    Kokkos::parallel_for(
        "lanczos-normalise", Kokkos::RangePolicy<Exec>(0, n),
        KOKKOS_LAMBDA(const int i) { Q(i, 0) /= Kokkos::sqrt(scratch(0)); });
    Index alive("lanczos-alive", 1);
    Kokkos::parallel_for(
        "lanczos-alive", Kokkos::RangePolicy<Exec>(0, 1),
        KOKKOS_LAMBDA(const int) { alive(0) = 1; });
    for (int i = 0; i < n; ++i) {
        Matrix q = makeMatrix(n, 1, "lanczos-qcol");
        Kokkos::parallel_for(
            "lanczos-load-q", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int r) {
                q(r, 0) = alive(0) != 0 ? Q(r, i) : 0.0;
            });
        Matrix kq = makeMatrix(n, 1, "lanczos-kq");
        applyNode(op, q, kq);
        auto adot = Kokkos::subview(alpha, i);
        Kokkos::parallel_reduce(
            "lanczos-alpha", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int r, double& acc) {
                acc += Q(r, i) * kq(r, 0);
            },
            adot);
        const int previous = i;
        Kokkos::parallel_for(
            "lanczos-three-term", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int r) {
                double value = kq(r, 0) - alpha(i) * Q(r, i);
                if (previous > 0)
                    value -= beta(previous - 1) * Q(r, previous - 1);
                v(r) = alive(0) != 0 ? value : 0.0;
            });
        for (int pass = 0; pass < 2; ++pass) {
            Vector coeff = makeVector(i + 1, "lanczos-coeff");
            for (int j = 0; j <= i; ++j) {
                auto dot = Kokkos::subview(coeff, j);
                Kokkos::parallel_reduce(
                    "lanczos-reorth", Kokkos::RangePolicy<Exec>(0, n),
                    KOKKOS_LAMBDA(const int r, double& acc) {
                        acc += Q(r, j) * v(r);
                    },
                    dot);
            }
            Kokkos::parallel_for(
                "lanczos-deflate", Kokkos::RangePolicy<Exec>(0, n),
                KOKKOS_LAMBDA(const int r) {
                    double value = v(r);
                    for (int j = 0; j <= i; ++j)
                        value -= coeff(j) * Q(r, j);
                    v(r) = value;
                });
        }
        auto bdot = Kokkos::subview(beta, i);
        Kokkos::parallel_reduce(
            "lanczos-beta", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int r, double& acc) { acc += v(r) * v(r); },
            bdot);
        Kokkos::parallel_for(
            "lanczos-beta-sqrt", Kokkos::RangePolicy<Exec>(0, 1),
            KOKKOS_LAMBDA(const int) {
                beta(i) = Kokkos::sqrt(beta(i));
                if (!(beta(i) > 1e-14)) alive(0) = 0;
            });
        if (i + 1 < n) {
            Kokkos::parallel_for(
                "lanczos-next", Kokkos::RangePolicy<Exec>(0, n),
                KOKKOS_LAMBDA(const int r) {
                    if (alive(0) == 0)
                        Q(r, i + 1) = 0.0;
                    else
                        Q(r, i + 1) = v(r) / beta(i);
                });
        }
    }
    Matrix A = makeMatrix(n, n, "lanczos-A");
    Matrix V = makeMatrix(n, n, "lanczos-V");
    Kokkos::parallel_for(
        "lanczos-jacobi", Kokkos::RangePolicy<Exec>(0, 1),
        KOKKOS_LAMBDA(const int) {
            int rank = 1;
            for (int i = 0; i + 1 < n; ++i) {
                if (beta(i) > 1e-14)
                    rank = i + 2;
                else
                    break;
            }
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) {
                    A(i, j) = 0.0;
                    V(i, j) = i == j ? 1.0 : 0.0;
                }
            for (int i = 0; i < rank; ++i) {
                A(i, i) = alpha(i);
                if (i + 1 < rank) {
                    A(i, i + 1) = beta(i);
                    A(i + 1, i) = beta(i);
                }
            }
            jacobiEigen(A, V, rank);
            double sum = 0.0;
            for (int i = 0; i < rank; ++i) {
                const double eig = A(i, i);
                if (!(eig > 0.0)) {
                    dest(0) = Kokkos::nan("");
                    return;
                }
                sum += Kokkos::log(eig);
            }
            dest(0) = sum;
        });
}

Vector constantVector(int n, double value, const char* label)
{
    Vector out = makeVector(n, label);
    Kokkos::parallel_for(
        "fill-constant", Kokkos::RangePolicy<Exec>(0, n),
        KOKKOS_LAMBDA(const int i) { out(i) = value; });
    return out;
}

}  // namespace

bool applyOnKokkosDevice(const SymmetricOperator& op, const Eigen::MatrixXd& X,
                         Eigen::MatrixXd& Y)
{
    ensureKokkos();
    if (X.rows() != op.order())
        throw std::invalid_argument("device apply has the wrong row count");
    TransferCounters ignored;
    const Node node = buildNode(op, &ignored);
    const int n = asInt(op.order(), "apply order");
    const int m = asInt(X.cols(), "apply columns");
    Matrix rhs = uploadMatrix(X, &ignored, "apply-x");
    Matrix image = makeMatrix(n, m, "apply-y");
    applyNode(node, rhs, image);
    Y = downloadMatrix(image, &ignored);
    return true;
}

bool kokkosFillStationaryTile(const StationaryGramOperator& op,
                              Eigen::Index row, Eigen::Index column,
                              Eigen::Index rows, Eigen::Index cols,
                              Eigen::MatrixXd& tile)
{
    ensureKokkos();
    TransferCounters ignored;
    Node node = buildNode(op, &ignored);
    const int n = orderOf(node);
    const int c0 = asInt(column, "tile column");
    const int r0 = asInt(row, "tile row");
    const int nr = asInt(rows, "tile rows");
    const int nc = asInt(cols, "tile cols");
    Matrix probe = makeMatrix(n, nc, "tile-probe");
    zeroMatrix(probe);
    Kokkos::parallel_for(
        "tile-ones", Kokkos::RangePolicy<Exec>(0, nc),
        KOKKOS_LAMBDA(const int j) { probe(c0 + j, j) = 1.0; });
    Matrix image = makeMatrix(n, nc, "tile-image");
    applyNode(node, probe, image);
    const Eigen::MatrixXd full = downloadMatrix(image, &ignored);
    tile = full.block(r0, 0, nr, nc);
    return true;
}

bool kokkosSchurUpdate(Eigen::MatrixXd& panel, const Eigen::MatrixXd& trail)
{
    ensureKokkos();
    if (trail.size() == 0) return true;
    TransferCounters ignored;
    Matrix a = uploadMatrix(panel, &ignored, "panel");
    Matrix t = uploadMatrix(trail, &ignored, "trail");
    const int height = static_cast<int>(a.extent(0));
    const int columns = static_cast<int>(a.extent(1));
    const int rank = static_cast<int>(t.extent(1));
    const int work = entries(height, columns);
    Kokkos::parallel_for(
        "panel-schur", Kokkos::RangePolicy<Exec>(0, work),
        KOKKOS_LAMBDA(const int id) {
            const int j = id / height;
            const int i = id - j * height;
            double sum = 0.0;
            for (int k = 0; k < rank; ++k)
                sum += t(i, k) * t(j, k);
            a(i, j) -= sum;
        });
    panel = downloadMatrix(a, &ignored);
    return true;
}

bool kokkosPanelFactor(Eigen::MatrixXd& panel, Eigen::Index columns,
                       double& logdet)
{
    ensureKokkos();
    TransferCounters ignored;
    Matrix a = uploadMatrix(panel, &ignored, "panel-factor");
    const int height = static_cast<int>(a.extent(0));
    const int width = asInt(columns, "panel width");
    Vector status = makeVector(2, "panel-status");
    Kokkos::parallel_for(
        "panel-cholesky", Kokkos::RangePolicy<Exec>(0, 1),
        KOKKOS_LAMBDA(const int) {
            status(0) = 1.0;
            status(1) = 0.0;
            for (int j = 0; j < width; ++j) {
                double diag = a(j, j);
                for (int k = 0; k < j; ++k)
                    diag -= a(j, k) * a(j, k);
                if (!(diag > 0.0)) {
                    status(0) = 0.0;
                    return;
                }
                a(j, j) = Kokkos::sqrt(diag);
                status(1) += 2.0 * Kokkos::log(a(j, j));
                for (int i = j + 1; i < height; ++i) {
                    double off = a(i, j);
                    for (int k = 0; k < j; ++k)
                        off -= a(i, k) * a(j, k);
                    a(i, j) = off / a(j, j);
                }
                for (int i = 0; i < j; ++i)
                    a(i, j) = 0.0;
            }
        });
    if (!(downloadScalar(status, &ignored) > 0.0)) return false;
    auto log_view = Kokkos::subview(status, 1);
    auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, log_view);
    ignored.scalar_device_to_host_bytes += sizeof(double);
    logdet += host();
    panel = downloadMatrix(a, &ignored);
    return true;
}

bool kokkosPanelSubstitute(Eigen::MatrixXd& y, const Eigen::MatrixXd& stored,
                           Eigen::Index start, bool backward)
{
    ensureKokkos();
    TransferCounters ignored;
    Matrix rhs = uploadMatrix(y, &ignored, "panel-rhs");
    Matrix factor = uploadMatrix(stored, &ignored, "panel-factor-stored");
    const int s = asInt(start, "panel start");
    const int w = static_cast<int>(factor.extent(1));
    const int height = static_cast<int>(factor.extent(0));
    const int cols = static_cast<int>(rhs.extent(1));
    Kokkos::parallel_for(
        "panel-substitute", Kokkos::RangePolicy<Exec>(0, 1),
        KOKKOS_LAMBDA(const int) {
            for (int c = 0; c < cols; ++c) {
                if (!backward) {
                    for (int j = 0; j < w; ++j) {
                        double sum = rhs(s + j, c);
                        for (int k = 0; k < j; ++k)
                            sum -= factor(j, k) * rhs(s + k, c);
                        rhs(s + j, c) = sum / factor(j, j);
                    }
                    for (int i = w; i < height; ++i) {
                        double sum = 0.0;
                        for (int k = 0; k < w; ++k)
                            sum += factor(i, k) * rhs(s + k, c);
                        rhs(s + i, c) -= sum;
                    }
                } else {
                    for (int k = 0; k < w; ++k) {
                        double sum = 0.0;
                        for (int i = w; i < height; ++i)
                            sum += factor(i, k) * rhs(s + i, c);
                        rhs(s + k, c) -= sum;
                    }
                    for (int j = w - 1; j >= 0; --j) {
                        double sum = rhs(s + j, c);
                        for (int k = j + 1; k < w; ++k)
                            sum -= factor(k, j) * rhs(s + k, c);
                        rhs(s + j, c) = sum / factor(j, j);
                    }
                }
            }
        });
    y = downloadMatrix(rhs, &ignored);
    return true;
}

ResidentCgReport residentConjugateGradientNlml(const SymmetricOperator& op,
                                               const Eigen::VectorXd& shift,
                                               const Eigen::VectorXd& rhs,
                                               double tolerance,
                                               int max_iterations)
{
    ensureKokkos();
    if (rhs.size() != op.order() || shift.size() != op.order())
        throw std::invalid_argument("resident CG dimensions do not match");
    ResidentCgReport report;
    const Node node = buildNode(op, &report.upload);
    const int n = asInt(op.order(), "nlml order");
    Matrix B = makeMatrix(n, 1, "cg-b");
    Vector uploaded = uploadVector(rhs, &report.upload, "cg-rhs");
    Vector diagonal = uploadVector(shift, &report.upload, "cg-shift");
    Kokkos::parallel_for(
        "cg-b-load", Kokkos::RangePolicy<Exec>(0, n),
        KOKKOS_LAMBDA(const int i) { B(i, 0) = uploaded(i); });
    Vector tol = constantVector(1, tolerance, "cg-tol");
    const int steps = std::max(0, std::min(max_iterations, n));
    CgBuffers solved;
    Matrix no_factor;
    Matrix no_chol;
    active_phase = &report.solve;
    conjugateGradients(node, diagonal, no_factor, no_chol, B, tol, steps,
                       solved);
    Vector logdet = makeVector(1, "nlml-logdet");
    lanczosLogDet(node, n, logdet);
    Vector quad = makeVector(1, "nlml-quad");
    auto q = Kokkos::subview(quad, 0);
    auto X = solved.X;
    Kokkos::parallel_reduce(
        "nlml-quad", Kokkos::RangePolicy<Exec>(0, n),
        KOKKOS_LAMBDA(const int i, double& acc) {
            acc += uploaded(i) * X(i, 0);
        },
        q);
    const double pi = std::acos(-1.0);
    Vector nlml = makeVector(1, "nlml");
    Kokkos::parallel_for(
        "nlml-assemble", Kokkos::RangePolicy<Exec>(0, 1),
        KOKKOS_LAMBDA(const int) {
            nlml(0) = 0.5 * static_cast<double>(n) * Kokkos::log(2.0 * pi) +
                      0.5 * logdet(0) + 0.5 * quad(0);
        });
    active_phase = nullptr;
    report.solution = downloadMatrix(solved.X, &report.result).col(0);
    report.nlml = downloadScalar(nlml, &report.result);
    if (const auto* dense = dynamic_cast<const DenseOperator*>(&op)) {
        const Eigen::VectorXd image = dense->matrix() * report.solution;
        report.converged = (image - rhs).norm() <= tolerance;
    } else {
        report.converged = std::isfinite(report.nlml);
    }
    return report;
}

BatchSolve batchConjugateGradientsOnDevice(
    const SymmetricOperator& op, const PivotedCholeskyPreconditioner& pre,
    const Eigen::MatrixXd& rhs, const BatchSolveSettings& settings)
{
    ensureKokkos();
    if (rhs.rows() != op.order() || pre.order() != op.order() ||
        settings.tolerance.size() != rhs.cols())
        throw std::invalid_argument("device CG dimensions do not match");
    const Node node = buildNode(op, nullptr);
    Matrix B = uploadMatrix(rhs, nullptr, "cg-block");
    Vector shift = uploadVector(pre.shift(), nullptr, "cg-shift");
    Matrix factor;
    Matrix chol;
    if (pre.rank() > 0) {
        factor = uploadMatrix(pre.factor(), nullptr, "cg-factor");
        const Eigen::MatrixXd lower = pre.capacitance().matrixL();
        chol = uploadMatrix(lower, nullptr, "cg-chol");
    }
    Vector tolerance = uploadVector(settings.tolerance, nullptr, "cg-tol");
    const int n = asInt(rhs.rows(), "cg rows");
    const int m = asInt(rhs.cols(), "cg cols");
    const double precondition = pre.solveFlops(m);
    const double per_iteration =
        op.applyFlops(m) + precondition +
        10.0 * static_cast<double>(n) * static_cast<double>(m);
    const int step_cap = static_cast<int>(
        std::min(static_cast<Eigen::Index>(n),
                 std::max(Eigen::Index{0}, settings.max_iterations)));
    int steps = 0;
    double spent = precondition;
    while (steps < step_cap && spent + per_iteration <= settings.flop_budget) {
        ++steps;
        spent += per_iteration;
    }
    CgBuffers solved;
    conjugateGradients(node, shift, factor, chol, B, tolerance, steps, solved);
    Vector log_value;
    Vector log_squared;
    Index overflow;
    quadratureFromCg(solved, log_value, log_squared, overflow);
    BatchSolve out;
    out.X = downloadMatrix(solved.X, nullptr);
    out.residual_norm = downloadVector(solved.residual, nullptr);
    out.initial_norm = downloadVector(solved.initial_rz, nullptr);
    const Eigen::VectorXd logs = downloadVector(log_value, nullptr);
    const Eigen::VectorXd logs2 = downloadVector(log_squared, nullptr);
    auto steps_host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, solved.nstep);
    auto updates_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                            solved.nupdate);
    auto overflow_host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, overflow);
    auto alpha_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                          solved.alpha_hist);
    auto beta_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                         solved.beta_hist);
    int used = 0;
    out.step.resize(static_cast<std::size_t>(m));
    out.update.resize(static_cast<std::size_t>(m));
    out.device_log.resize(static_cast<std::size_t>(m));
    out.device_log_squared.resize(static_cast<std::size_t>(m));
    for (int c = 0; c < m; ++c) {
        if (overflow_host(c) != 0)
            throw std::logic_error(
                "device Lanczos quadrature has no tridiagonal for " +
                std::to_string(overflow_host(c)) + " steps");
        used = std::max(used, steps_host(c));
        auto& a = out.step[static_cast<std::size_t>(c)];
        auto& b = out.update[static_cast<std::size_t>(c)];
        a.resize(static_cast<std::size_t>(steps_host(c)));
        b.resize(static_cast<std::size_t>(updates_host(c)));
        for (int i = 0; i < steps_host(c); ++i)
            a[static_cast<std::size_t>(i)] = alpha_host(i, c);
        for (int i = 0; i < updates_host(c); ++i)
            b[static_cast<std::size_t>(i)] = beta_host(i, c);
        out.device_log[static_cast<std::size_t>(c)] = logs(c);
        out.device_log_squared[static_cast<std::size_t>(c)] = logs2(c);
    }
    out.iterations = used;
    out.flops = precondition + per_iteration * static_cast<double>(used);
    out.budget_exhausted =
        steps < step_cap && spent + per_iteration > settings.flop_budget;
    out.converged = true;
    for (int c = 0; c < m; ++c)
        if (!(out.residual_norm(c) <= settings.tolerance(c)))
            out.converged = false;
    return out;
}

namespace {

struct StableArgMax {
    using reducer = StableArgMax;
    using value_type = Kokkos::ValLocScalar<double, int>;
    using result_view_type = Kokkos::View<value_type, Mem>;
    result_view_type value;

    KOKKOS_INLINE_FUNCTION explicit StableArgMax(const result_view_type& view)
        : value(view)
    {
    }
    KOKKOS_INLINE_FUNCTION void join(value_type& dest,
                                     const value_type& src) const
    {
        if (src.val > dest.val || (src.val == dest.val && src.loc < dest.loc))
            dest = src;
    }
    KOKKOS_INLINE_FUNCTION void init(value_type& entry) const
    {
        entry.val = Kokkos::reduction_identity<double>::max();
        entry.loc = Kokkos::reduction_identity<int>::min();
    }
    KOKKOS_INLINE_FUNCTION value_type& reference() const
    {
        return *value.data();
    }
    KOKKOS_INLINE_FUNCTION result_view_type view() const
    {
        return value;
    }
    KOKKOS_INLINE_FUNCTION bool references_scalar() const
    {
        return false;
    }
};

void deviceDiagonal(const Node& node, Vector& out);

void deviceDiagonal(const Node& node, Vector& out)
{
    const int n = orderOf(node);
    out = makeVector(n, "pivot-diagonal");
    if (n == 0) return;
    if (node.kind == Kind::Stationary) {
        const int points = static_cast<int>(node.A.extent(0));
        const double variance = node.variance;
        const double inv = 1.0 / (node.length * node.length);
        auto metric = node.metric;
        const int gram = node.gram;
        const bool ard = metric.extent(0) == static_cast<std::size_t>(node.dim);
        Kokkos::parallel_for(
            "pivot-stationary-diagonal", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i) {
                if (gram == 0) {
                    out(i) = variance;
                    return;
                }
                const int block = i / points;
                if (block == 0) {
                    out(i) = variance;
                    return;
                }
                const int component = block - 1;
                const double scale = ard ? metric(component) : inv;
                out(i) = variance * scale;
            });
        return;
    }
    if (node.kind == Kind::Dense) {
        auto matrix = node.A;
        Kokkos::parallel_for(
            "pivot-dense-diagonal", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i) { out(i) = matrix(i, i); });
        return;
    }
    if (node.kind == Kind::Shift) {
        Vector base;
        deviceDiagonal(node.kids[0], base);
        auto added = node.diag;
        auto rank = node.rank;
        Kokkos::parallel_for(
            "pivot-shift-diagonal", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i) {
                out(i) = base(i) + added(i);
                if (rank.extent(0) != 0) out(i) += rank(i) * rank(i);
            });
        return;
    }
    if (node.kind == Kind::Permute) {
        Vector base;
        deviceDiagonal(node.kids[0], base);
        auto map = node.permutation;
        Kokkos::parallel_for(
            "pivot-permute-diagonal", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i) { out(i) = base(map(i)); });
        return;
    }
    if (node.kind == Kind::Scale) {
        Vector base;
        deviceDiagonal(node.kids[0], base);
        const double scale = node.scale;
        Kokkos::parallel_for(
            "pivot-scale-diagonal", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i) { out(i) = scale * base(i); });
        return;
    }
    Matrix probe("pivot-probe", static_cast<std::size_t>(n), 1);
    Matrix image("pivot-image", static_cast<std::size_t>(n), 1);
    for (int j = 0; j < n; ++j) {
        zeroMatrix(probe);
        Kokkos::parallel_for(
            "pivot-unit", Kokkos::RangePolicy<Exec>(0, 1),
            KOKKOS_LAMBDA(const int) { probe(j, 0) = 1.0; });
        applyNode(node, probe, image);
        auto dest = Kokkos::subview(out, j);
        auto column = Kokkos::subview(image, Kokkos::ALL, 0);
        Kokkos::parallel_for(
            "pivot-copy-diag", Kokkos::RangePolicy<Exec>(0, 1),
            KOKKOS_LAMBDA(const int) { dest() = column(j); });
    }
}

}  // namespace

bool kokkosPartialPivotedCholesky(
    const SymmetricOperator& kernel,
    const std::function<bool(Eigen::Index, double, double)>& keep_going,
    PartialCholesky& result)
{
    if (dynamic_cast<const CallbackOperator*>(&kernel) != nullptr) return false;
    ensureKokkos();
    const Node node = buildNode(kernel, nullptr);
    const int n = orderOf(node);
    Vector residual;
    deviceDiagonal(node, residual);
    std::vector<Vector> columns;
    std::vector<int> pivot_index;
    result = PartialCholesky{};
    result.flops = 0.0;
    const double column_flops = kernel.applyFlops(1);
    while (static_cast<int>(columns.size()) < n) {
        const int rank = static_cast<int>(columns.size());
        auto trace = makeVector(1, "pivot-trace");
        Kokkos::parallel_reduce(
            "pivot-trace", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i, double& acc) { acc += residual(i); },
            Kokkos::subview(trace, 0));
        const double residual_trace = downloadScalar(trace, nullptr);
        if (result.residual_trace.empty())
            result.residual_trace.push_back(residual_trace);
        if (!keep_going(rank, result.residual_trace.back(), result.flops))
            break;
        auto located = Kokkos::View<StableArgMax::value_type, Mem>(
            std::string("pivot-argmax"));
        Kokkos::parallel_reduce(
            "pivot-argmax", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i, StableArgMax::value_type& best) {
                const double value = residual(i);
                if (value > best.val || (value == best.val && i < best.loc)) {
                    best.val = value;
                    best.loc = i;
                }
            },
            StableArgMax(located));
        auto host =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, located);
        const int pivot = host().loc;
        const double diagonal = host().val;
        if (!(diagonal > 0.0) || !std::isfinite(diagonal)) break;
        Matrix probe("pivot-column-probe", static_cast<std::size_t>(n), 1);
        zeroMatrix(probe);
        Kokkos::parallel_for(
            "pivot-e", Kokkos::RangePolicy<Exec>(0, 1),
            KOKKOS_LAMBDA(const int) { probe(pivot, 0) = 1.0; });
        Matrix image("pivot-column", static_cast<std::size_t>(n), 1);
        applyNode(node, probe, image);
        Vector column = makeVector(n, "pivot-l");
        Kokkos::parallel_for(
            "pivot-load-column", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i) { column(i) = image(i, 0); });
        for (int k = 0; k < rank; ++k) {
            auto scale =
                Kokkos::subview(columns[static_cast<std::size_t>(k)], pivot);
            auto previous = columns[static_cast<std::size_t>(k)];
            Kokkos::parallel_for(
                "pivot-deflate", Kokkos::RangePolicy<Exec>(0, n),
                KOKKOS_LAMBDA(const int i) {
                    column(i) -= scale() * previous(i);
                });
        }
        const double root = std::sqrt(diagonal);
        Kokkos::parallel_for(
            "pivot-normalise", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i) { column(i) /= root; });
        for (const int previous: pivot_index) {
            Kokkos::parallel_for(
                "pivot-zero", Kokkos::RangePolicy<Exec>(0, 1),
                KOKKOS_LAMBDA(const int) { column(previous) = 0.0; });
        }
        Kokkos::parallel_for(
            "pivot-residual", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i) {
                residual(i) -= column(i) * column(i);
                if (residual(i) < 0.0) residual(i) = 0.0;
            });
        Kokkos::parallel_for(
            "pivot-clear", Kokkos::RangePolicy<Exec>(0, 1),
            KOKKOS_LAMBDA(const int) { residual(pivot) = 0.0; });
        columns.push_back(column);
        pivot_index.push_back(pivot);
        result.flops += pivotFlops(column_flops, n, rank);
        auto updated = makeVector(1, "pivot-trace-next");
        Kokkos::parallel_reduce(
            "pivot-trace-next", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const int i, double& acc) { acc += residual(i); },
            Kokkos::subview(updated, 0));
        result.residual_trace.push_back(downloadScalar(updated, nullptr));
    }
    result.factor.resize(n, static_cast<Eigen::Index>(columns.size()));
    for (std::size_t k = 0; k < columns.size(); ++k)
        result.factor.col(static_cast<Eigen::Index>(k)) =
            downloadVector(columns[k], nullptr);
    result.pivots.resize(pivot_index.size());
    for (std::size_t k = 0; k < pivot_index.size(); ++k)
        result.pivots[k] = pivot_index[k];
    result.residual_diagonal = downloadVector(residual, nullptr);
    return true;
}

MatrixFreePhaseReport residentMatrixFreePhases(const SymmetricOperator& op,
                                               const Eigen::VectorXd& shift,
                                               const Eigen::VectorXd& rhs,
                                               double tolerance)
{
    ensureKokkos();
    if (rhs.size() != op.order() || shift.size() != op.order())
        throw std::invalid_argument(
            "matrix-free phase dimensions do not match");
    MatrixFreePhaseReport report;
    TransferCounters setup;
    const Node node = buildNode(op, &setup);
    const int n = asInt(op.order(), "phase order");
    Vector diagonal = uploadVector(shift, &setup, "phase-shift");
    Vector uploaded = uploadVector(rhs, &setup, "phase-rhs");
    Matrix B = makeMatrix(n, 1, "phase-b");
    Kokkos::parallel_for(
        "phase-b", Kokkos::RangePolicy<Exec>(0, n),
        KOKKOS_LAMBDA(const int i) { B(i, 0) = uploaded(i); });

    // Fit: one pivoted column, with the argmax left on device, then CG.
    // Nothing in this window is copied back.
    active_phase = &report.fit;
    Vector residual = makeVector(n, "phase-diag");
    for (int j = 0; j < n; ++j) {
        const int column = j;
        Matrix probe = makeMatrix(n, 1, "phase-e");
        zeroMatrix(probe);
        Kokkos::parallel_for(
            "phase-unit", Kokkos::RangePolicy<Exec>(0, 1),
            KOKKOS_LAMBDA(const int) { probe(column, 0) = 1.0; });
        Matrix image = makeMatrix(n, 1, "phase-col");
        applyNode(node, probe, image);
        Kokkos::parallel_for(
            "phase-diag-store", Kokkos::RangePolicy<Exec>(0, 1),
            KOKKOS_LAMBDA(const int) { residual(column) = image(column, 0); });
    }
    auto located = Kokkos::View<StableArgMax::value_type, Mem>(
        std::string("phase-argmax"));
    Kokkos::parallel_reduce(
        "phase-argmax", Kokkos::RangePolicy<Exec>(0, n),
        KOKKOS_LAMBDA(const int i, StableArgMax::value_type& best) {
            const double value = residual(i);
            if (value > best.val || (value == best.val && i < best.loc)) {
                best.val = value;
                best.loc = i;
            }
        },
        StableArgMax(located));
    Matrix pivot_probe = makeMatrix(n, 1, "phase-pivot-e");
    zeroMatrix(pivot_probe);
    Kokkos::parallel_for(
        "phase-pivot-place", Kokkos::RangePolicy<Exec>(0, 1),
        KOKKOS_LAMBDA(const int) { pivot_probe(located().loc, 0) = 1.0; });
    Matrix pivot_image = makeMatrix(n, 1, "phase-pivot-col");
    applyNode(node, pivot_probe, pivot_image);
    Vector tol = constantVector(1, tolerance, "phase-tol");
    CgBuffers solved;
    Matrix no_factor;
    Matrix no_chol;
    const int steps = std::max(1, n);
    conjugateGradients(node, diagonal, no_factor, no_chol, B, tol, steps,
                       solved);
    active_phase = nullptr;

    active_phase = &report.nlml;
    Vector logdet = makeVector(1, "phase-logdet");
    lanczosLogDet(node, n, logdet);
    Vector quad = makeVector(1, "phase-quad");
    auto q = Kokkos::subview(quad, 0);
    auto X = solved.X;
    Kokkos::parallel_reduce(
        "phase-quad", Kokkos::RangePolicy<Exec>(0, n),
        KOKKOS_LAMBDA(const int i, double& acc) {
            acc += uploaded(i) * X(i, 0);
        },
        q);
    const double pi = std::acos(-1.0);
    Vector nlml = makeVector(1, "phase-nlml");
    Kokkos::parallel_for(
        "phase-nlml", Kokkos::RangePolicy<Exec>(0, 1),
        KOKKOS_LAMBDA(const int) {
            nlml(0) = 0.5 * static_cast<double>(n) * Kokkos::log(2.0 * pi) +
                      0.5 * logdet(0) + 0.5 * quad(0);
        });
    active_phase = nullptr;

    // Gradient: the derivative-Gram product is a matvec. The reduction
    // that would enter the hyperparameter gradient stays on device.
    active_phase = &report.gradient;
    Matrix grad_image = makeMatrix(n, 1, "phase-grad");
    applyNode(node, solved.X, grad_image);
    Vector grad = makeVector(1, "phase-grad-dot");
    Kokkos::parallel_reduce(
        "phase-grad-dot", Kokkos::RangePolicy<Exec>(0, n),
        KOKKOS_LAMBDA(const int i, double& acc) {
            acc += grad_image(i, 0) * X(i, 0);
        },
        Kokkos::subview(grad, 0));
    active_phase = nullptr;

    active_phase = &report.predict;
    Matrix ones = makeMatrix(n, 1, "phase-ones");
    Kokkos::parallel_for(
        "phase-ones", Kokkos::RangePolicy<Exec>(0, n),
        KOKKOS_LAMBDA(const int i) { ones(i, 0) = 1.0; });
    Matrix prediction = makeMatrix(n, 1, "phase-predict");
    applyNode(node, ones, prediction);
    active_phase = nullptr;

    active_phase = &report.variance;
    Vector variance = makeVector(1, "phase-variance");
    Kokkos::parallel_reduce(
        "phase-variance", Kokkos::RangePolicy<Exec>(0, n),
        KOKKOS_LAMBDA(const int i, double& acc) {
            acc += prediction(i, 0) * prediction(i, 0);
        },
        Kokkos::subview(variance, 0));
    active_phase = nullptr;

    report.solution = downloadMatrix(solved.X, nullptr).col(0);
    report.nlml_value = downloadScalar(nlml, nullptr);
    report.variance_value = downloadScalar(variance, nullptr);
    if (const auto* dense = dynamic_cast<const DenseOperator*>(&op)) {
        const Eigen::VectorXd image = dense->matrix() * report.solution;
        report.converged = (image - rhs).norm() <= tolerance * rhs.norm();
    } else {
        report.converged = std::isfinite(report.nlml_value);
    }
    return report;
}

#endif

}  // namespace gpr::linalg::linop
