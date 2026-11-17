// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

// Device half of the INT8 Scheme II engine (see CudaEngine.h and
// SchemeII.h). Residues prepared on the host are multiplied on INT8 tensor
// cores (cublasGemmStridedBatchedEx, CUBLAS_COMPUTE_32I, one batch entry
// per modulus). Every partial sum is an integer of magnitude at most
// chunk * 128 * 128 = 2^30, so the INT32 accumulation is exact for any
// kernel, split or summation order cuBLAS selects. The products are reduced
// modulo p_t and the integer A'B' is reconstructed per entry with the limb
// arithmetic of Context::Impl::blockReconstruct; the steps that round are
// written with explicit round-to-nearest intrinsics and the file is compiled
// with -fmad=false, so no product is contracted into a fused multiply-add.
// The device therefore returns the bits the CPU reconstruction returns.

#include "CudaEngine.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef GPR_SCHEME2_CUDA_COLUMN_THREADS
#define GPR_SCHEME2_CUDA_COLUMN_THREADS 256
#endif
#ifndef GPR_SCHEME2_CUDA_RECON_THREADS
#define GPR_SCHEME2_CUDA_RECON_THREADS 128
#endif

namespace {

constexpr int kMaxModuli = 24;
constexpr int kMaxLimbs = 8;
constexpr std::int64_t kAlign = 16;  // tensor-core alignment, in bytes
constexpr std::int64_t kMaxChunk = 65536;
constexpr int kColumnThreads = GPR_SCHEME2_CUDA_COLUMN_THREADS;
constexpr int kReconstructThreads = GPR_SCHEME2_CUDA_RECON_THREADS;
static_assert(kColumnThreads >= 32 && kColumnThreads <= 1024 &&
              kColumnThreads % 32 == 0);
static_assert(kReconstructThreads >= 32 && kReconstructThreads <= 1024 &&
              kReconstructThreads % 32 == 0);

void check(cudaError_t status, const char* what)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(status));
}

void check(cublasStatus_t status, const char* what)
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": cuBLAS status " +
                                 std::to_string(static_cast<int>(status)));
}

std::int64_t roundUp(std::int64_t v, std::int64_t to)
{
    return (v + to - 1) / to * to;
}

struct Buffer {
    void* pointer = nullptr;
    std::size_t capacity = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept
        : pointer(other.pointer), capacity(other.capacity)
    {
        other.pointer = nullptr;
        other.capacity = 0;
    }
    ~Buffer()
    {
        if (pointer) cudaFree(pointer);
    }
    void reserve(std::size_t bytes)
    {
        if (bytes <= capacity) return;
        if (pointer) check(cudaFree(pointer), "cudaFree");
        pointer = nullptr;
        capacity = 0;
        check(cudaMalloc(&pointer, bytes), "cudaMalloc");
        capacity = bytes;
    }
    template <class T>
    T* as()
    {
        return static_cast<T*>(pointer);
    }
    template <class T>
    const T* as() const
    {
        return static_cast<const T*>(pointer);
    }
};

// Kernel parameters: the CRT tables of one plan, passed by value.
struct Crt {
    int count;
    int limbs;
    double radix;
    double inverse_radix;
    double inverse_modulus;
    unsigned moduli[kMaxModuli];
    double weight[kMaxModuli * kMaxLimbs];
    double modulus[kMaxLimbs];
    double place[kMaxLimbs];
};

// out[e * pitch + l] = in[l * extent + e] for one modulus block.
__global__ void transposeRows(const std::int8_t* __restrict__ in,
                              std::int64_t extent, std::int64_t depth,
                              std::int8_t* __restrict__ out,
                              std::int64_t pitch)
{
    __shared__ std::int8_t tile[32][33];
    const std::int64_t e0 = static_cast<std::int64_t>(blockIdx.x) * 32;
    const std::int64_t l0 = static_cast<std::int64_t>(blockIdx.y) * 32;
    for (int dy = threadIdx.y; dy < 32; dy += blockDim.y) {
        const std::int64_t e = e0 + threadIdx.x, l = l0 + dy;
        if (e < extent && l < depth) tile[dy][threadIdx.x] = in[l * extent + e];
    }
    __syncthreads();
    for (int dy = threadIdx.y; dy < 32; dy += blockDim.y) {
        const std::int64_t e = e0 + dy, l = l0 + threadIdx.x;
        if (e < extent && l < depth) out[e * pitch + l] = tile[threadIdx.x][dy];
    }
}

// Moduli of the residue pass.
struct Moduli {
    int count;
    double p[kMaxModuli];
    double inverse[kMaxModuli];  // 1.0 / p, as the host computes it
};

// The operations of the host residue pass (Context::Impl::prepare): the
// integer y = rint(v 2^h 2^(s-h)) and its symmetric residues
// r = y - p rint(y / p), applied twice; fma returns y - q p exactly.
__device__ inline void residuesOf(double v, int exponent, const Moduli& mod,
                                  std::int8_t* out, std::int64_t step)
{
    const int h = exponent / 2;
    const double y = rint(
        __dmul_rn(__dmul_rn(v, ldexp(1.0, h)), ldexp(1.0, exponent - h)));
    for (int t = 0; t < mod.count; ++t) {
        const double p = mod.p[t];
        const double inverse = mod.inverse[t];
        const double low = -floor(p / 2);
        const double high = p - 1 + low;
        double r = fma(-rint(__dmul_rn(y, inverse)), p, y);
        r = fma(-rint(__dmul_rn(r, inverse)), p, r);
        r = r > high ? r - p : r;
        r = r < low ? r + p : r;
        out[t * step] = static_cast<std::int8_t>(
            static_cast<std::uint8_t>(static_cast<int>(r)));
    }
}

// Slab with e contiguous: in[l * extent + e] for l < count (inner offset
// l0) to out[t * stride + e * pitch + l0 + l], transposed through shared
// memory.
__global__ void rowResidues(const double* __restrict__ in, std::int64_t extent,
                            std::int64_t l0, std::int64_t count,
                            const int* __restrict__ exponents, Moduli mod,
                            std::int8_t* __restrict__ out, std::int64_t pitch,
                            std::int64_t stride)
{
    __shared__ std::int8_t tile[kMaxModuli][32][33];
    const std::int64_t e0 = static_cast<std::int64_t>(blockIdx.x) * 32;
    const std::int64_t lb = static_cast<std::int64_t>(blockIdx.y) * 32;
    for (int dy = threadIdx.y; dy < 32; dy += blockDim.y) {
        const std::int64_t e = e0 + threadIdx.x, l = lb + dy;
        if (e < extent && l < count)
            residuesOf(in[l * extent + e], exponents[e], mod,
                       &tile[0][dy][threadIdx.x], 32 * 33);
    }
    __syncthreads();
    for (int dy = threadIdx.y; dy < 32; dy += blockDim.y) {
        const std::int64_t e = e0 + dy, l = lb + threadIdx.x;
        if (e < extent && l < count)
            for (int t = 0; t < mod.count; ++t)
                out[t * stride + e * pitch + l0 + l] = tile[t][threadIdx.x][dy];
    }
}

// Slab with l contiguous: in[(e - e0) * depth + l] for e in
// [e0, e0 + count) to out[t * stride + e * pitch + l].
__global__ void columnResidues(const double* __restrict__ in,
                               std::int64_t depth, std::int64_t e0,
                               std::int64_t count,
                               const int* __restrict__ exponents, Moduli mod,
                               std::int8_t* __restrict__ out,
                               std::int64_t pitch, std::int64_t stride)
{
    const std::int64_t l =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t e = e0 + blockIdx.y;
    if (l >= depth || blockIdx.y >= count) return;
    residuesOf(in[(e - e0) * depth + l], exponents[e], mod,
               out + e * pitch + l, stride);
}

__device__ inline int residue(int value, int p)
{
    const int r = value % p;  // exact; the sign follows value
    return r < 0 ? r + p : r;
}

// acc_t = (acc_t + C_t mod p_t) mod p_t, or C_t mod p_t on the first chunk.
__global__ void accumulateResidues(const std::int32_t* __restrict__ c,
                                   std::int32_t* __restrict__ acc,
                                   std::int64_t size, Crt crt, int first)
{
    const std::int64_t q =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (q >= size) return;
    for (int t = 0; t < crt.count; ++t) {
        const int p = static_cast<int>(crt.moduli[t]);
        const int v = residue(c[t * size + q], p);
        const int sum = first ? v : acc[t * size + q] + v;
        acc[t * size + q] = sum >= p ? sum - p : sum;
    }
}

// P_ij from the residues of A'B' (INT32 products of the last chunk, plus
// the accumulated residues of the earlier chunks when acc is not null).
// Mirrors Context::Impl::blockReconstruct operation by operation.
__global__ void reconstruct(const std::int32_t* __restrict__ c,
                            const std::int32_t* __restrict__ acc,
                            std::int64_t ldc, std::int64_t size,
                            std::int64_t m, std::int64_t n,
                            const int* __restrict__ row_exp,
                            const int* __restrict__ col_exp, Crt crt,
                            double* __restrict__ out)
{
    const std::int64_t i =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t j = blockIdx.y;
    if (i >= m || j >= n) return;
    const std::int64_t q = i + j * ldc;
    const int limbs = crt.limbs;
    double x[kMaxLimbs];
    for (int l = 0; l < limbs; ++l)
        x[l] = 0.0;
    // T_l = sum_t r_t w_tl: every product and partial sum is an integer
    // below 2^52 and exact.
    for (int t = 0; t < crt.count; ++t) {
        const int p = static_cast<int>(crt.moduli[t]);
        int v = residue(c[t * size + q], p);
        if (acc) {
            v += acc[t * size + q];
            v = v >= p ? v - p : v;
        }
        const double r = static_cast<double>(v);
        for (int l = 0; l < limbs; ++l)
            x[l] = __dadd_rn(x[l], __dmul_rn(r, crt.weight[t * limbs + l]));
    }
    // q = round(S / M) from the limbs, then X = S - q M limb by limb.
    double est = x[limbs - 1];
    for (int l = limbs - 2; l >= 0; --l)
        est = __dadd_rn(__dmul_rn(est, crt.radix), x[l]);
    est = rint(__dmul_rn(est, crt.inverse_modulus));
    for (int l = 0; l < limbs; ++l)
        x[l] = __dsub_rn(x[l], __dmul_rn(est, crt.modulus[l]));
    for (int l = 0; l + 1 < limbs; ++l) {
        const double carry = floor(__dmul_rn(x[l], crt.inverse_radix));
        x[l] = __dsub_rn(x[l], __dmul_rn(carry, crt.radix));
        x[l + 1] = __dadd_rn(x[l + 1], carry);
    }
    const double sign = x[limbs - 1] < 0.0 ? -1.0 : 1.0;
    for (int l = 0; l < limbs; ++l)
        x[l] = __dmul_rn(x[l], sign);
    for (int l = 0; l + 1 < limbs; ++l) {
        const double carry = floor(__dmul_rn(x[l], crt.inverse_radix));
        x[l] = __dsub_rn(x[l], __dmul_rn(carry, crt.radix));
        x[l + 1] = __dadd_rn(x[l + 1], carry);
    }
    // Nonnegative limbs summed from the top with TwoSum, rounded once.
    double hi = __dmul_rn(x[limbs - 1], crt.place[limbs - 1]);
    double lo = 0.0;
    for (int l = limbs - 2; l >= 0; --l) {
        const double term = __dmul_rn(x[l], crt.place[l]);
        const double s = __dadd_rn(hi, term);
        const double bb = __dsub_rn(s, hi);
        const double e =
            __dadd_rn(__dsub_rn(hi, __dsub_rn(s, bb)), __dsub_rn(term, bb));
        hi = s;
        lo = __dadd_rn(lo, e);
    }
    const double v = __dadd_rn(hi, lo);
    const long long shift =
        -(static_cast<long long>(row_exp[i]) + static_cast<long long>(col_exp[j]));
    const unsigned long long bits =
        static_cast<unsigned long long>(__double_as_longlong(v));
    const long long biased = static_cast<long long>((bits >> 52) & 0x7FF);
    const long long target = biased + shift;
    double scaled;
    if (v != 0.0 && biased > 0 && target > 0 && target < 0x7FF)
        scaled = __longlong_as_double(static_cast<long long>(
            bits + (static_cast<unsigned long long>(shift) << 52)));
    else
        scaled = ldexp(v, static_cast<int>(shift));
    out[i + j * m] = __dmul_rn(scaled, sign);
}

int localRank()
{
    for (const char* name: {"OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID",
                            "MV2_COMM_WORLD_LOCAL_RANK", "PMI_LOCAL_RANK",
                            "SLURM_LOCALID"})
        if (const char* v = std::getenv(name); v && *v) return std::atoi(v);
    return 0;
}

// Residues of one operand on the device: block t holds rows e of
// op(A) (or columns of op(B)) as [e * pitch + l], zero beyond depth and
// for kAlign extra rows beyond extent, so padded products read zeros.
struct DeviceOperand {
    std::int64_t extent = 0, depth = 0, pitch = 0, rows_alloc = 0;
    std::int64_t stride = 0;  // bytes per modulus block
    Buffer data;
    Buffer exponents;
};

// Device seconds per phase of the runs, from CUDA events, when
// GPR_SCHEME2_PROFILE is set: operand upload, INT8 products, reduction and
// reconstruction, result download.
struct Phases {
    bool enabled = false;
    cudaEvent_t mark[2] = {nullptr, nullptr};
    double seconds[4] = {0, 0, 0, 0};
    double gemm_ops = 0.0;  // 2 m n k per modulus, padded shapes
};

struct Engine {
    int device = 0;
    Phases phases;
    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;
    cudaDeviceProp properties{};
    Buffer staging, products, accumulated, values, gemm_c;
    std::vector<DeviceOperand> operands;
    std::vector<double> host_values;
    std::mutex mutex;
    std::size_t runs = 0, gemms = 0;
    double seconds = 0.0;

    ~Engine()
    {
        cudaSetDevice(device);
        operands.clear();
        if (handle) cublasDestroy(handle);
        if (stream) cudaStreamDestroy(stream);
        if (phases.enabled) {
            std::fprintf(stderr,
                         "[scheme2-cuda] device=%d runs=%zu gemms=%zu "
                         "wall_seconds=%.6f upload=%.6f gemm=%.6f "
                         "reconstruct=%.6f download=%.6f int8_tops=%.2f\n",
                         device, runs, gemms, seconds, phases.seconds[0],
                         phases.seconds[1], phases.seconds[2],
                         phases.seconds[3],
                         phases.seconds[1] > 0
                             ? phases.gemm_ops / phases.seconds[1] * 1e-12
                             : 0.0);
            for (cudaEvent_t e: phases.mark)
                if (e) cudaEventDestroy(e);
        }
    }

    void begin()
    {
        if (phases.enabled) cudaEventRecord(phases.mark[0], stream);
    }
    void end(int phase)
    {
        if (!phases.enabled) return;
        cudaEventRecord(phases.mark[1], stream);
        cudaEventSynchronize(phases.mark[1]);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, phases.mark[0], phases.mark[1]);
        phases.seconds[phase] += ms * 1e-3;
    }

    // Copies one modulus block of a row operand ([l * extent + e]) and
    // transposes it into [e * pitch + l].
    void uploadRows(const std::int8_t* host, std::int64_t extent,
                    std::int64_t depth, std::int64_t host_ld,
                    std::int8_t* device_out, std::int64_t pitch)
    {
        staging.reserve(static_cast<std::size_t>(extent * depth));
        check(cudaMemcpy2DAsync(staging.pointer, extent, host, host_ld, extent,
                                depth, cudaMemcpyHostToDevice, stream),
              "copy row residues");
        const dim3 block(32, 8);
        const dim3 grid(static_cast<unsigned>((extent + 31) / 32),
                        static_cast<unsigned>((depth + 31) / 32));
        transposeRows<<<grid, block, 0, stream>>>(
            staging.as<std::int8_t>(), extent, depth, device_out, pitch);
        check(cudaGetLastError(), "transpose row residues");
    }

    void uploadColumns(const std::int8_t* host, std::int64_t extent,
                       std::int64_t depth, std::int64_t host_ld,
                       std::int8_t* device_out, std::int64_t pitch)
    {
        check(cudaMemcpy2DAsync(device_out, pitch, host, host_ld, depth,
                                extent, cudaMemcpyHostToDevice, stream),
              "copy column residues");
    }

    // Residues of an operand given by its binary64 values, formed on the
    // device in slabs of at most 32 Mi values. Values with e contiguous are
    // transposed through shared memory; the residues are [e * pitch + l].
    void uploadValues(const gpr_scheme2_cuda_operand_v1& h, DeviceOperand& d,
                      const Moduli& mod)
    {
        constexpr std::int64_t slab = std::int64_t{32} << 20;
        const bool l_major = h.l_contiguous != 0;
        const std::int64_t length = l_major ? h.depth : h.extent;
        const std::int64_t columns = l_major ? h.extent : h.depth;
        if (h.ld < length) throw std::invalid_argument("invalid operand stride");
        const std::int64_t group =
            std::max<std::int64_t>(1, slab / std::max<std::int64_t>(1, length));
        staging.reserve(static_cast<std::size_t>(
                            std::min(group, columns) * length) *
                        sizeof(double));
        for (std::int64_t c0 = 0; c0 < columns; c0 += group) {
            const std::int64_t count = std::min(group, columns - c0);
            check(cudaMemcpy2DAsync(
                      staging.pointer,
                      static_cast<std::size_t>(length) * sizeof(double),
                      h.values + c0 * h.ld,
                      static_cast<std::size_t>(h.ld) * sizeof(double),
                      static_cast<std::size_t>(length) * sizeof(double),
                      static_cast<std::size_t>(count), cudaMemcpyHostToDevice,
                      stream),
                  "copy operand values");
            if (!l_major) {
                const dim3 block(32, 8);
                const dim3 grid(static_cast<unsigned>((h.extent + 31) / 32),
                                static_cast<unsigned>((count + 31) / 32));
                rowResidues<<<grid, block, 0, stream>>>(
                    staging.as<double>(), h.extent, c0, count,
                    d.exponents.as<int>(), mod, d.data.as<std::int8_t>(),
                    d.pitch, d.stride);
            } else {
                const dim3 grid(
                    static_cast<unsigned>((h.depth + kColumnThreads - 1) /
                                          kColumnThreads),
                    static_cast<unsigned>(count));
                columnResidues<<<grid, kColumnThreads, 0, stream>>>(
                    staging.as<double>(), h.depth, c0, count,
                    d.exponents.as<int>(), mod, d.data.as<std::int8_t>(),
                    d.pitch, d.stride);
            }
            check(cudaGetLastError(), "operand residues");
        }
    }

    void allocate(DeviceOperand& d, std::int64_t extent, std::int64_t depth,
                  int count)
    {
        d.extent = extent;
        d.depth = depth;
        d.pitch = roundUp(std::max<std::int64_t>(depth, 1), kAlign);
        d.rows_alloc = roundUp(extent, kAlign) + kAlign;
        d.stride = d.rows_alloc * d.pitch;
        d.data.reserve(static_cast<std::size_t>(d.stride * count));
        check(cudaMemsetAsync(d.data.pointer, 0,
                              static_cast<std::size_t>(d.stride * count),
                              stream),
              "clear residues");
    }

    // C_t (mp x np, ldc = mp) = R_t S_t over inner [l0, l0 + kc) for every
    // modulus t, R and S in the padded device layout.
    void batchedProduct(const DeviceOperand& r, std::int64_t row0,
                        const DeviceOperand& s, std::int64_t col0,
                        std::int64_t mp, std::int64_t np, std::int64_t l0,
                        std::int64_t kc, int count, std::int32_t* c)
    {
        const std::int64_t kp = roundUp(kc, kAlign);
        const std::int32_t one = 1, zero = 0;
        // cuBLAS takes the dimensions and leading dimensions as int.
        constexpr std::int64_t int_limit = std::numeric_limits<int>::max();
        if (std::max({mp, np, kp, r.pitch, s.pitch}) > int_limit)
            throw std::length_error("INT8 batched GEMM dimension exceeds the "
                                    "32-bit range of cuBLAS");
        check(cublasGemmStridedBatchedEx(
                  handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(mp),
                  static_cast<int>(np), static_cast<int>(kp), &one,
                  r.data.as<std::int8_t>() + row0 * r.pitch + l0, CUDA_R_8I,
                  static_cast<int>(r.pitch), r.stride,
                  s.data.as<std::int8_t>() + col0 * s.pitch + l0, CUDA_R_8I,
                  static_cast<int>(s.pitch), s.stride, &zero, c, CUDA_R_32I,
                  static_cast<int>(mp), mp * np, count, CUBLAS_COMPUTE_32I,
                  CUBLAS_GEMM_DEFAULT),
              "INT8 batched GEMM");
        ++gemms;
        phases.gemm_ops += 2.0 * mp * np * kp * count;
    }

    std::size_t freeBytes() const
    {
        std::size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
        return free;
    }

    void run(const gpr_scheme2_cuda_table_v1& table,
             const gpr_scheme2_cuda_operand_v1* ops, int op_count,
             const gpr_scheme2_cuda_task_v1* tasks, int task_count)
    {
        const auto start = std::chrono::steady_clock::now();
        const int count = table.count;
        if (count < 1 || count > kMaxModuli || table.limbs < 1 ||
            table.limbs > kMaxLimbs || table.chunk < 1 ||
            table.chunk > kMaxChunk)
            throw std::invalid_argument("unsupported Scheme II table");
        Crt crt{};
        crt.count = count;
        crt.limbs = table.limbs;
        crt.radix = std::ldexp(1.0, table.beta_bits);
        crt.inverse_radix = std::ldexp(1.0, -table.beta_bits);
        crt.inverse_modulus = table.inverse_modulus;
        for (int t = 0; t < count; ++t) {
            crt.moduli[t] = table.moduli[t];
            if (table.moduli[t] > 256 || !table.inverse_p)
                throw std::invalid_argument("INT8 moduli exceed 256");
        }
        for (int q = 0; q < count * table.limbs; ++q)
            crt.weight[q] = table.weight[q];
        for (int l = 0; l < table.limbs; ++l) {
            crt.modulus[l] = table.modulus[l];
            crt.place[l] = std::ldexp(1.0, l * table.beta_bits);
        }
        Moduli mod{};
        mod.count = count;
        for (int t = 0; t < count; ++t) {
            mod.p[t] = static_cast<double>(table.moduli[t]);
            mod.inverse[t] = table.inverse_p[t];
        }
        // Operands, once per call.
        begin();
        operands.resize(static_cast<std::size_t>(op_count));
        std::int64_t depth = -1;
        for (int o = 0; o < op_count; ++o) {
            const auto& h = ops[o];
            if (depth >= 0 && h.depth != depth)
                throw std::invalid_argument("Scheme II operands differ in k");
            depth = h.depth;
            auto& d = operands[static_cast<std::size_t>(o)];
            allocate(d, h.extent, h.depth, count);
            d.exponents.reserve(
                static_cast<std::size_t>(std::max<std::int64_t>(h.extent, 1)) *
                sizeof(int));
            check(cudaMemcpyAsync(d.exponents.pointer, h.exponents,
                                  static_cast<std::size_t>(h.extent) *
                                      sizeof(int),
                                  cudaMemcpyHostToDevice, stream),
                  "copy exponents");
            if (h.values) {
                uploadValues(h, d, mod);
                continue;
            }
            if (!h.residues)
                throw std::invalid_argument("Scheme II operand without data");
            const std::int64_t block = h.extent * h.depth;
            for (int t = 0; t < count; ++t) {
                std::int8_t* out = d.data.as<std::int8_t>() + t * d.stride;
                if (h.rows)
                    uploadRows(h.residues + t * block, h.extent, h.depth,
                               h.extent, out, d.pitch);
                else
                    uploadColumns(h.residues + t * block, h.extent, h.depth,
                                  h.depth, out, d.pitch);
            }
        }
        end(0);
        if (depth <= 0) throw std::invalid_argument("empty Scheme II product");
        const std::int64_t chunks = (depth + table.chunk - 1) / table.chunk;
        // Output tiles: per entry `count` INT32 products, as many residues
        // when k spans several chunks, and one binary64 value.
        const std::size_t per_entry =
            static_cast<std::size_t>(count) * 4 * (chunks > 1 ? 2 : 1) + 8;
        const std::size_t budget = freeBytes() / 2 +
                                   products.capacity + accumulated.capacity +
                                   values.capacity;
        std::int64_t tile = 8192;
        while (tile > 256 && static_cast<std::size_t>(tile) * tile * per_entry >
                                 budget)
            tile /= 2;
        for (int u = 0; u < task_count; ++u) {
            const auto& task = tasks[u];
            if (task.m <= 0 || task.n <= 0) continue;
            const auto& r = operands.at(static_cast<std::size_t>(task.rows));
            const auto& s = operands.at(static_cast<std::size_t>(task.cols));
            if (task.row0 < 0 || task.col0 < 0 ||
                task.row0 + task.m > r.extent ||
                task.col0 + task.n > s.extent || !task.values ||
                task.ld < task.m)
                throw std::invalid_argument("invalid Scheme II task");
            for (std::int64_t i0 = 0; i0 < task.m; i0 += tile)
                for (std::int64_t j0 = 0; j0 < task.n; j0 += tile) {
                    const std::int64_t mt = std::min(tile, task.m - i0);
                    const std::int64_t nt = std::min(tile, task.n - j0);
                    const std::int64_t mp = roundUp(mt, kAlign);
                    const std::int64_t np = roundUp(nt, kAlign);
                    const std::int64_t size = mp * np;
                    products.reserve(static_cast<std::size_t>(size) * count *
                                     sizeof(std::int32_t));
                    if (chunks > 1)
                        accumulated.reserve(static_cast<std::size_t>(size) *
                                            count * sizeof(std::int32_t));
                    values.reserve(static_cast<std::size_t>(mt * nt) *
                                   sizeof(double));
                    begin();
                    for (std::int64_t ch = 0; ch < chunks; ++ch) {
                        const std::int64_t l0 = ch * table.chunk;
                        const std::int64_t kc =
                            std::min(table.chunk, depth - l0);
                        batchedProduct(r, task.row0 + i0, s, task.col0 + j0,
                                       mp, np, l0, kc, count,
                                       products.as<std::int32_t>());
                        if (ch + 1 < chunks) {
                            const unsigned blocks =
                                static_cast<unsigned>((size + 255) / 256);
                            accumulateResidues<<<blocks, 256, 0, stream>>>(
                                products.as<std::int32_t>(),
                                accumulated.as<std::int32_t>(), size, crt,
                                ch == 0);
                            check(cudaGetLastError(), "accumulate residues");
                        }
                    }
                    end(1);
                    begin();
                    const dim3 grid(
                        static_cast<unsigned>((mt + kReconstructThreads - 1) /
                                              kReconstructThreads),
                        static_cast<unsigned>(nt));
                    reconstruct<<<grid, kReconstructThreads, 0, stream>>>(
                        products.as<std::int32_t>(),
                        chunks > 1 ? accumulated.as<std::int32_t>() : nullptr,
                        mp, size, mt, nt,
                        r.exponents.as<int>() + task.row0 + i0,
                        s.exponents.as<int>() + task.col0 + j0, crt,
                        values.as<double>());
                    check(cudaGetLastError(), "reconstruct");
                    end(2);
                    begin();
                    check(cudaMemcpy2DAsync(
                              task.values + i0 + j0 * task.ld,
                              static_cast<std::size_t>(task.ld) * sizeof(double),
                              values.pointer,
                              static_cast<std::size_t>(mt) * sizeof(double),
                              static_cast<std::size_t>(mt) * sizeof(double),
                              static_cast<std::size_t>(nt),
                              cudaMemcpyDeviceToHost, stream),
                          "copy products");
                    check(cudaStreamSynchronize(stream), "Scheme II product");
                    end(3);
                }
        }
        check(cudaStreamSynchronize(stream), "Scheme II run");
        ++runs;
        seconds += std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - start)
                       .count();
    }

    void gemmS8(std::int64_t m, std::int64_t n, std::int64_t k,
                const std::int8_t* r, std::int64_t ldr, const std::int8_t* s,
                std::int64_t lds, std::int32_t* c, std::int64_t ldc)
    {
        if (m <= 0 || n <= 0) return;
        if (k < 1 || k > kMaxChunk || ldr < m || lds < k || ldc < m)
            throw std::invalid_argument("invalid INT8 product");
        DeviceOperand dr, ds;
        allocate(dr, m, k, 1);
        allocate(ds, n, k, 1);
        uploadRows(r, m, k, ldr, dr.data.as<std::int8_t>(), dr.pitch);
        uploadColumns(s, n, k, lds, ds.data.as<std::int8_t>(), ds.pitch);
        const std::int64_t mp = roundUp(m, kAlign), np = roundUp(n, kAlign);
        gemm_c.reserve(static_cast<std::size_t>(mp * np) * sizeof(std::int32_t));
        batchedProduct(dr, 0, ds, 0, mp, np, 0, k, 1,
                       gemm_c.as<std::int32_t>());
        check(cudaMemcpy2DAsync(c, static_cast<std::size_t>(ldc) * 4,
                                gemm_c.pointer, static_cast<std::size_t>(mp) * 4,
                                static_cast<std::size_t>(m) * 4,
                                static_cast<std::size_t>(n),
                                cudaMemcpyDeviceToHost, stream),
              "copy INT32 product");
        check(cudaStreamSynchronize(stream), "INT8 product");
    }
};

void diagnostic(char* error, std::size_t capacity, const char* text)
{
    if (error && capacity) std::snprintf(error, capacity, "%s", text);
}

}  // namespace

extern "C" __attribute__((visibility("default"))) void*
gpr_scheme2_cuda_create_v1(int device, char* error, size_t capacity)
{
    try {
        int devices = 0;
        check(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
        if (devices < 1) throw std::runtime_error("no CUDA device");
        auto engine = std::make_unique<Engine>();
        engine->device = device >= 0 ? device : localRank() % devices;
        if (engine->device >= devices)
            throw std::invalid_argument("CUDA device out of range");
        check(cudaSetDevice(engine->device), "cudaSetDevice");
        check(cudaGetDeviceProperties(&engine->properties, engine->device),
              "cudaGetDeviceProperties");
        check(cudaStreamCreateWithFlags(&engine->stream,
                                        cudaStreamNonBlocking),
              "cudaStreamCreate");
        check(cublasCreate(&engine->handle), "cublasCreate");
        check(cublasSetStream(engine->handle, engine->stream),
              "cublasSetStream");
        check(cublasSetPointerMode(engine->handle, CUBLAS_POINTER_MODE_HOST),
              "cublasSetPointerMode");
        if (const char* flag = std::getenv("GPR_SCHEME2_PROFILE");
            flag && *flag) {
            engine->phases.enabled = true;
            for (cudaEvent_t& e: engine->phases.mark)
                check(cudaEventCreate(&e), "cudaEventCreate");
        }
        return engine.release();
    } catch (const std::exception& exception) {
        diagnostic(error, capacity, exception.what());
        return nullptr;
    }
}

extern "C" __attribute__((visibility("default"))) void
gpr_scheme2_cuda_destroy_v1(void* engine)
{
    delete static_cast<Engine*>(engine);
}

extern "C" __attribute__((visibility("default"))) int
gpr_scheme2_cuda_describe_v1(void* engine, char* text, size_t capacity)
{
    if (!engine) return 1;
    const auto& e = *static_cast<Engine*>(engine);
    if (text && capacity)
        std::snprintf(text, capacity, "device=%d %s sm_%d%d", e.device,
                      e.properties.name, e.properties.major,
                      e.properties.minor);
    return 0;
}

extern "C" __attribute__((visibility("default"))) int
gpr_scheme2_cuda_run_v1(void* engine, const gpr_scheme2_cuda_table_v1* table,
                        const gpr_scheme2_cuda_operand_v1* operands,
                        int32_t operand_count,
                        const gpr_scheme2_cuda_task_v1* tasks,
                        int32_t task_count, char* error, size_t capacity)
{
    try {
        if (!engine || !table || operand_count < 0 || task_count < 0)
            throw std::invalid_argument("invalid Scheme II device run");
        auto& e = *static_cast<Engine*>(engine);
        std::lock_guard lock(e.mutex);
        check(cudaSetDevice(e.device), "cudaSetDevice");
        e.run(*table, operands, operand_count, tasks, task_count);
        return 0;
    } catch (const std::exception& exception) {
        diagnostic(error, capacity, exception.what());
        return 1;
    }
}

extern "C" __attribute__((visibility("default"))) int
gpr_scheme2_cuda_gemm_s8_v1(void* engine, int64_t m, int64_t n, int64_t k,
                            const int8_t* r, int64_t ldr, const int8_t* s,
                            int64_t lds, int32_t* c, int64_t ldc, char* error,
                            size_t capacity)
{
    try {
        if (!engine) throw std::invalid_argument("invalid Scheme II device");
        auto& e = *static_cast<Engine*>(engine);
        std::lock_guard lock(e.mutex);
        check(cudaSetDevice(e.device), "cudaSetDevice");
        e.gemmS8(m, n, k, r, ldr, s, lds, c, ldc);
        return 0;
    } catch (const std::exception& exception) {
        diagnostic(error, capacity, exception.what());
        return 1;
    }
}
