// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

// Ozaki Scheme II matrix products on the CPU (Ozaki, Uchino and Imamura,
// "Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix
// multiplication using an integer modular technique", arXiv:2504.08009).
//
// C = alpha op(A) op(B) + beta C is evaluated as follows.
//
//  1. Row i of op(A) is scaled by 2^s_i and column j of op(B) by 2^t_j and
//     both are rounded to integers A', B' with |A'|, |B'| <= 2^(bits-1).
//     s_i depends only on max_l |op(A)_il| and t_j only on max_l |op(B)_lj|
//     (or on exponents the caller supplies from global maxima), so the
//     integer of an output entry does not depend on which other rows or
//     columns are in the same call.
//  2. For pairwise coprime moduli p_1..p_N with product M, the residues of
//     A' and B' modulo p_t are multiplied by an ordinary GEMM whose
//     arithmetic is exact: FP64 with chunk (p_t/2)^2 <= 2^53 (Section 3.2
//     of the paper) or INT8 with INT32 accumulation (Section 3.1). An exact
//     GEMM returns the same integers for any blocking, summation order or
//     thread count.
//  3. The residues of A'B' are combined with the Chinese Remainder Theorem
//     into the integer A'B' itself, which is unique because
//     2 k 2^(2 bits - 2) (1 + 2^-16) < M. The reconstruction is exact
//     integer arithmetic carried in binary64 limbs.
//  4. The integer is rounded to binary64 (faithfully: the limbs are summed
//     in double-word arithmetic) and unscaled by 2^-(s_i + t_j). Then
//     C = alpha P + beta C, elementwise.
//
// The result of an entry is a function of row i of op(A), column j of op(B)
// and bits alone. Two engines that use the same bits return identical
// bits, whatever their moduli; a split of m or n across calls, ranks or
// threads returns identical bits as well.
//
// Error. With a_i = max_l |op(A)_il|, b_j = max_l |op(B)_lj| the rounding
// to integers moves each operand entry by at most a_i 2^(1-bits) (resp.
// b_j 2^(1-bits)), so before the final rounding
//   |P_ij - (op(A) op(B))_ij| <= k a_i b_j (2^(2-bits) + 2^(2-2 bits)).
// For the default bits = 56 this is k a_i b_j 2^-54 (1 + 2^-54), half of
// the worst case k u a_i b_j (u = 2^-53) of the bound gamma_k (|A||B|)_ij
// for an FP64 GEMM. The final rounding adds at most 2u |P_ij|.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gpr::linalg::schemeii {

enum class Engine { Fp64, Int8 };
enum class Int8Provider { Auto, Builtin, Mkl, Onednn, Cuda };

inline constexpr int kDefaultBits = 56;
inline constexpr int kMaxBits = 62;

struct Options {
    Engine engine = Engine::Fp64;
    /// Integer width of the scaled operands. Zero selects kDefaultBits, or,
    /// with moduli set, the largest width that the moduli support.
    int bits = 0;
    /// Number of moduli. Zero selects the fewest that support bits.
    int moduli = 0;
    Int8Provider provider = Int8Provider::Auto;
    /// Shared library of the INT8 provider. Empty searches the defaults.
    std::string library;
    /// CUDA device of provider=cuda; negative selects the local MPI rank
    /// modulo the visible device count.
    int device = -1;
    /// Worker threads. Zero asks the thread source at each product.
    int threads = 0;
    /// Output block of one work item: residue workspace per thread is
    /// (N + 2) * block_rows * block_cols * 8 bytes.
    std::int64_t block_rows = 512;
    std::int64_t block_cols = 256;
    /// Bytes of prepared operand residues in one Context::gemm call; larger
    /// products are processed in row and column panels.
    std::size_t panel_bytes = std::size_t{2} << 30;
    /// provider=cuda: runs whose products total fewer multiply-adds
    /// (sum of m n k) stay on the host, in an FP64 engine with the same bits
    /// and therefore the same results; transfers and launches would cost
    /// more than the product.
    double device_min = 16777216.0;
};

/// Parses "scheme2:<fp64|int8>[:bits=B][:moduli=N][:provider=P]
/// [:library=PATH][:device=D][:device_min=W][:threads=T][:block_rows=R]
/// [:block_cols=C]".
/// provider=cuda multiplies on INT8 tensor cores through
/// libgpr_scheme2_cuda.so (CudaEngine.h) and returns the bits of the CPU
/// providers: residues are prepared on the host, every product and
/// reconstruction of a run happens on the device.
/// Throws std::invalid_argument.
Options parseOptions(std::string_view spec);
bool isSpec(std::string_view spec) noexcept;

/// Moduli for one inner dimension k.
struct Plan {
    int bits = 0;
    std::int64_t k = 0;
    std::int64_t chunk = 0;  // inner length of one exact GEMM
    std::vector<std::uint32_t> moduli;
    double log2_modulus_product = 0.0;
};

/// s with max_abs * 2^s < 2^(bits-1) <= 2 max_abs * 2^s; zero for zero.
/// Computed from a global maximum it is the exponent to supply when the
/// rows or columns of one product are split across calls along k.
int scaleExponent(double max_abs, int bits) noexcept;

class Context;

/// Scaled residues of op(A) (row operand, m x k) or op(B) (column operand,
/// k x n) for every modulus of a plan.
class Operand {
public:
    Operand();
    Operand(Operand&&) noexcept;
    Operand& operator=(Operand&&) noexcept;
    ~Operand();
    [[nodiscard]] std::int64_t extent() const noexcept;  // m or n
    [[nodiscard]] std::int64_t depth() const noexcept;   // k
    [[nodiscard]] const std::vector<int>& exponents() const noexcept;
    [[nodiscard]] std::size_t bytes() const noexcept;

    struct Data;

private:
    friend class Context;
    std::unique_ptr<Data> data_;
};

/// One output block: C[row0 + i, col0 + j] for i < m, j < n, written at
/// c + i + j * ldc, from rows row0.. of `rows` and columns col0.. of `cols`.
struct Task {
    const Operand* rows = nullptr;
    std::int64_t row0 = 0;
    std::int64_t m = 0;
    const Operand* cols = nullptr;
    std::int64_t col0 = 0;
    std::int64_t n = 0;
    double alpha = 1.0;
    double beta = 0.0;
    double* c = nullptr;
    std::int64_t ldc = 0;
};

class Context {
public:
    explicit Context(Options options);
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    [[nodiscard]] const Options& options() const noexcept;
    /// One line naming engine, provider, bits and moduli for k.
    [[nodiscard]] std::string describe(std::int64_t k) const;
    [[nodiscard]] Plan plan(std::int64_t k) const;

    /// Thread count used when Options::threads is zero.
    void setThreadSource(int (*source)());

    /// Row operand from op(A) (m x k). Exponents override the row maxima.
    Operand prepareRows(const double* a, std::int64_t lda, bool transpose,
                        std::int64_t m, std::int64_t k, const Plan& plan,
                        const int* exponents = nullptr) const;
    /// Column operand from op(B) (k x n).
    Operand prepareColumns(const double* b, std::int64_t ldb, bool transpose,
                           std::int64_t k, std::int64_t n, const Plan& plan,
                           const int* exponents = nullptr) const;

    /// Runs every task; the outputs must not overlap and all tasks share k.
    /// Throws on a non-finite result.
    void run(std::span<const Task> tasks) const;

    /// C = alpha op(A) op(B) + beta C with column-major storage. Workspace
    /// is bounded by Options::panel_bytes plus the block residues.
    void gemm(bool transpose_a, bool transpose_b, std::int64_t m,
              std::int64_t n, std::int64_t k, double alpha, const double* a,
              std::int64_t lda, const double* b, std::int64_t ldb, double beta,
              double* c, std::int64_t ldc) const;

    /// Residues in [0, p_t) of A'B' for the block of a task, stored as
    /// out[t * m * n + i + j * m]. With a split inner dimension, sum these
    /// over the parts modulo p_t (exact in int64) and pass the sums to
    /// reconstruct(); prepare every part with the exponents of the whole
    /// rows and columns and the plan of the whole k.
    void residues(const Task& task, std::vector<std::uint32_t>& out) const;
    /// C block from summed residues (see residues()).
    void reconstruct(const Plan& plan, std::span<const std::uint32_t> residues,
                     std::span<const int> row_exponents,
                     std::span<const int> column_exponents, std::int64_t m,
                     std::int64_t n, double alpha, double beta, double* c,
                     std::int64_t ldc) const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

/// Moduli of an engine for an inner chunk length, largest first.
std::vector<std::uint32_t> engineModuli(Engine engine, std::int64_t chunk);
/// Inner chunk length of one exact GEMM for an engine.
std::int64_t engineChunk(Engine engine, std::int64_t k);

}  // namespace gpr::linalg::schemeii
