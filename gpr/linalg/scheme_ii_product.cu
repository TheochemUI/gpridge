#if !defined(__CUDACC_RTC__)
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <initializer_list>
#include <limits>
#endif
#include <kernel_float.h>

#include "OzakiSchemeII.h"

// VEC_LEN is the kernel_float vector length. tune_kernel defines it.
#ifndef VEC_LEN
#define VEC_LEN 4
#endif

using residue_vec = kernel_float::vec<unsigned long long, VEC_LEN>;

__device__ uint32_t lane_residue(int64_t sig, uint32_t modulus)
{
    int64_t reduced = sig % static_cast<int64_t>(modulus);
    if (reduced < 0) reduced += static_cast<int64_t>(modulus);
    return static_cast<uint32_t>(reduced);
}

__device__ uint32_t pow2_mod_device(int exponent, uint32_t modulus)
{
    uint64_t result = 1;
    uint64_t base = 2 % modulus;
    while (exponent > 0) {
        if (exponent & 1) result = (result * base) % modulus;
        base = (base * base) % modulus;
        exponent >>= 1;
    }
    return static_cast<uint32_t>(result);
}

// Groups partition chunks of VEC_LEN terms. Partial sums are residues, so
// combining groups modulo the same modulus preserves the integer product.
__device__ uint32_t
vec_modular_product(const gpr::linalg::SchemeIIIntegers& scaled,
                    uint32_t modulus, int group, int groups)
{
    uint64_t acc = 0;
    for (int index = group * VEC_LEN; index < scaled.length;
         index += groups * VEC_LEN) {
        residue_vec left_mod(0ull);
        residue_vec right_mod(0ull);
        unsigned long long shifts[VEC_LEN];
        bool in_window[VEC_LEN];
        for (int lane = 0; lane < VEC_LEN; ++lane) {
            in_window[lane] = false;
            shifts[lane] = 0;
            if (index + lane >= scaled.length) continue;
            if (scaled.left_sig[index + lane] == 0 ||
                scaled.right_sig[index + lane] == 0)
                continue;
            const int shift = scaled.left_exp[index + lane] +
                              scaled.right_exp[index + lane] - scaled.align_exp;
            if (shift < 0) continue;
            left_mod.set(lane,
                         lane_residue(scaled.left_sig[index + lane], modulus));
            right_mod.set(
                lane, lane_residue(scaled.right_sig[index + lane], modulus));
            shifts[lane] = pow2_mod_device(shift, modulus);
            in_window[lane] = true;
        }
        residue_vec product = left_mod * right_mod;
        for (int lane = 0; lane < VEC_LEN; ++lane) {
            if (!in_window[lane]) continue;
            uint64_t term = product.get(lane) % modulus;
            term = (term * shifts[lane]) % modulus;
            acc += term;
            if (acc >= modulus) acc -= modulus;
        }
    }
    return static_cast<uint32_t>(acc);
}

// Each block owns one product. Its residue lanes meet before reconstruction,
// and the signed accumulator stays on lane zero across every exponent window.
__device__ double block_product(const double* left, const double* right, int n)
{
    __shared__ __align__(
        16) unsigned char raw[sizeof(gpr::linalg::SchemeIIIntegers) * 2];
    __shared__ char consumed[gpr::linalg::SchemeIIIntegers::kMaxTerms];
    __shared__ uint32_t residues[gpr::linalg::kSchemeIIModulusCount];
    __shared__ uint32_t partials[32];
    __shared__ bool valid;
    __shared__ bool has_window;
    constexpr int moduli = gpr::linalg::kSchemeIIModulusCount;
    if (n < 0 || blockDim.x < moduli) return nan("");
    const int groups = blockDim.x < 32 ? blockDim.x / moduli : 32 / moduli;
    for (int byte = threadIdx.x; byte < static_cast<int>(sizeof(raw));
         byte += blockDim.x)
        raw[byte] = 0;
    __syncthreads();
    auto* scaled = reinterpret_cast<gpr::linalg::SchemeIIIntegers*>(raw);
    auto* window = reinterpret_cast<gpr::linalg::SchemeIIIntegers*>(
        raw + sizeof(gpr::linalg::SchemeIIIntegers));
    gpr::linalg::ExactProductAccumulator total{};
    for (int offset = 0; offset < n;) {
        const int remaining = n - offset;
        const int count = remaining < gpr::linalg::SchemeIIIntegers::kMaxTerms
                              ? remaining
                              : gpr::linalg::SchemeIIIntegers::kMaxTerms;
        if (threadIdx.x == 0)
            valid = gpr::linalg::scaleSchemeII(left + offset, right + offset,
                                               count, scaled);
        for (int i = threadIdx.x; i < gpr::linalg::SchemeIIIntegers::kMaxTerms;
             i += blockDim.x)
            consumed[i] = 0;
        __syncthreads();
        if (!valid) return nan("");
        while (true) {
            if (threadIdx.x == 0)
                has_window =
                    gpr::linalg::takeSchemeIIWindow(*scaled, consumed, window);
            __syncthreads();
            if (!has_window) break;
            if (threadIdx.x < groups * moduli)
                partials[threadIdx.x] = vec_modular_product(
                    *window, gpr::linalg::schemeIIModulus(threadIdx.x % moduli),
                    threadIdx.x / moduli, groups);
            __syncthreads();
            if (threadIdx.x < moduli) {
                const uint32_t modulus =
                    gpr::linalg::schemeIIModulus(threadIdx.x);
                uint64_t residue = 0;
                for (int group = 0; group < groups; ++group) {
                    residue += partials[group * moduli + threadIdx.x];
                    if (residue >= modulus) residue -= modulus;
                }
                residues[threadIdx.x] = static_cast<uint32_t>(residue);
            }
            __syncthreads();
            if (threadIdx.x == 0)
                total.add(gpr::linalg::crtSchemeII(residues),
                          window->align_exp);
        }
        offset += count;
    }
    return threadIdx.x == 0 ? total.value() : 0.0;
}

extern "C" __global__ void scheme_ii_product(const double* left,
                                             const double* right, int n,
                                             double* out)
{
    if (blockIdx.x != 0) return;
    const double value = block_product(left, right, n);
    if (threadIdx.x == 0) out[0] = value;
}

extern "C" __global__ void scheme_ii_products(const double* left,
                                              const double* right,
                                              const int* offsets, double* out)
{
    const int index = blockIdx.x;
    const int start = offsets[index];
    const int n = offsets[index + 1] - start;
    const double value = block_product(left + start, right + start, n);
    if (threadIdx.x == 0) out[index] = value;
}

#if !defined(__CUDACC_RTC__)
namespace {

// A caller thread owns one stream and one host/device pair on its current
// device. Every launch completes on that stream before the storage is reused.
class ProductWorkspace {
public:
    ProductWorkspace() = default;
    ProductWorkspace(const ProductWorkspace&) = delete;
    ProductWorkspace& operator=(const ProductWorkspace&) = delete;

    ~ProductWorkspace()
    {
        release();
    }

    cudaError_t reserve(size_t bytes)
    {
        int current = -1;
        cudaError_t status = cudaGetDevice(&current);
        if (status != cudaSuccess) return status;
        if (device_id_ != current) {
            status = release();
            if (status != cudaSuccess) return status;
            status = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
            if (status != cudaSuccess) return status;
            device_id_ = current;
        }
        if (bytes <= capacity_) return cudaSuccess;
        size_t capacity = std::max(capacity_, size_t{4096});
        while (capacity < bytes) {
            if (capacity > std::numeric_limits<size_t>::max() / 2) {
                capacity = bytes;
                break;
            }
            capacity *= 2;
        }
        void* device = nullptr;
        void* host = nullptr;
        status = cudaMalloc(&device, capacity);
        if (status != cudaSuccess) return status;
        status = cudaMallocHost(&host, capacity);
        if (status != cudaSuccess) {
            cudaFree(device);
            return status;
        }
        if (device_ != nullptr) status = cudaFree(device_);
        if (host_ != nullptr) {
            const cudaError_t freed = cudaFreeHost(host_);
            if (status == cudaSuccess) status = freed;
        }
        device_ = static_cast<unsigned char*>(device);
        host_ = static_cast<unsigned char*>(host);
        capacity_ = capacity;
        return status;
    }

    unsigned char* host() const
    {
        return host_;
    }
    unsigned char* device() const
    {
        return device_;
    }
    cudaStream_t stream() const
    {
        return stream_;
    }

private:
    cudaError_t release()
    {
        if (device_id_ < 0) return cudaSuccess;
        int current = -1;
        cudaError_t status = cudaGetDevice(&current);
        if (status != cudaSuccess) return status;
        if (current != device_id_) {
            status = cudaSetDevice(device_id_);
            if (status != cudaSuccess) return status;
        }
        status = cudaStreamSynchronize(stream_);
        for (cudaError_t freed:
             {device_ != nullptr ? cudaFree(device_) : cudaSuccess,
              host_ != nullptr ? cudaFreeHost(host_) : cudaSuccess,
              cudaStreamDestroy(stream_)}) {
            if (status == cudaSuccess) status = freed;
        }
        if (current != device_id_) {
            const cudaError_t restored = cudaSetDevice(current);
            if (status == cudaSuccess) status = restored;
        }
        device_id_ = -1;
        stream_ = nullptr;
        device_ = nullptr;
        host_ = nullptr;
        capacity_ = 0;
        return status;
    }

    int device_id_ = -1;
    cudaStream_t stream_ = nullptr;
    unsigned char* device_ = nullptr;
    unsigned char* host_ = nullptr;
    size_t capacity_ = 0;
};

}  // namespace

// Operands and offsets share one upload. Each output has an exact accumulator,
// including cancellation across chunks of a long dot. Pinned staging storage
// stays alive until the stream completes, and results are published together.
extern "C" int scheme_ii_products_launch_v1(const double* const* left,
                                            const double* const* right,
                                            const int* lengths, int count,
                                            double* out)
{
    if (count < 0 || (count > 0 && (!left || !right || !lengths || !out)))
        return static_cast<int>(cudaErrorInvalidValue);
    if (count == 0) return 0;
    int total = 0;
    for (int i = 0; i < count; ++i) {
        if (lengths[i] < 0 || (lengths[i] > 0 && (!left[i] || !right[i])) ||
            lengths[i] > INT_MAX - total)
            return static_cast<int>(cudaErrorInvalidValue);
        total += lengths[i];
    }
    if (total == 0) {
        std::fill(out, out + count, 0.0);
        return 0;
    }
    constexpr size_t maximum = std::numeric_limits<size_t>::max();
    if (static_cast<size_t>(total) > maximum / (2 * sizeof(double)) ||
        static_cast<size_t>(count) > maximum / sizeof(double) ||
        static_cast<size_t>(count) + 1 > maximum / sizeof(int))
        return static_cast<int>(cudaErrorInvalidValue);
    const size_t operand_bytes =
        2 * sizeof(double) * static_cast<size_t>(total);
    const size_t offset_bytes = sizeof(int) * (static_cast<size_t>(count) + 1);
    const size_t result_bytes = sizeof(double) * static_cast<size_t>(count);
    if (offset_bytes > maximum - operand_bytes)
        return static_cast<int>(cudaErrorInvalidValue);
    const size_t input_bytes = operand_bytes + offset_bytes;
    if (input_bytes > maximum - (alignof(double) - 1))
        return static_cast<int>(cudaErrorInvalidValue);
    const size_t result_offset =
        (input_bytes + alignof(double) - 1) & ~(alignof(double) - 1);
    if (result_bytes > maximum - result_offset)
        return static_cast<int>(cudaErrorInvalidValue);

    thread_local ProductWorkspace workspace;
    cudaError_t status = workspace.reserve(result_offset + result_bytes);
    if (status != cudaSuccess) return static_cast<int>(status);
    auto* packed_left = reinterpret_cast<double*>(workspace.host());
    auto* packed_right = packed_left + total;
    auto* offsets = reinterpret_cast<int*>(workspace.host() + operand_bytes);
    auto* result = reinterpret_cast<double*>(workspace.host() + result_offset);
    offsets[0] = 0;
    for (int i = 0; i < count; ++i) {
        offsets[i + 1] = offsets[i] + lengths[i];
        if (lengths[i] == 0) continue;
        std::copy_n(left[i], lengths[i], packed_left + offsets[i]);
        std::copy_n(right[i], lengths[i], packed_right + offsets[i]);
    }
    auto* device_left = reinterpret_cast<double*>(workspace.device());
    auto* device_right = device_left + total;
    auto* device_offsets =
        reinterpret_cast<int*>(workspace.device() + operand_bytes);
    auto* device_out =
        reinterpret_cast<double*>(workspace.device() + result_offset);
    status = cudaMemcpyAsync(workspace.device(), workspace.host(), input_bytes,
                             cudaMemcpyHostToDevice, workspace.stream());
    if (status == cudaSuccess) {
        scheme_ii_products<<<count, 32, 0, workspace.stream()>>>(
            device_left, device_right, device_offsets, device_out);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(result, device_out, result_bytes,
                                 cudaMemcpyDeviceToHost, workspace.stream());
    const cudaError_t completed = cudaStreamSynchronize(workspace.stream());
    if (status == cudaSuccess) status = completed;
    if (status == cudaSuccess) std::copy_n(result, count, out);
    return static_cast<int>(status);
}

// Version 2 retains integer totals across every chunk of an arbitrary-length
// product. The entry point lets callers reject a library with rounded chunks.
extern "C" int scheme_ii_product_launch_v2(const double* left,
                                           const double* right, int n,
                                           double* out)
{
    return scheme_ii_products_launch_v1(&left, &right, &n, 1, out);
}

extern "C" int scheme_ii_product_launch(const double* left, const double* right,
                                        int n, double* out)
{
    return scheme_ii_product_launch_v2(left, right, n, out);
}
#endif
