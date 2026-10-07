#if !defined(__CUDACC_RTC__)
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <initializer_list>
#include <new>
#include <vector>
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

// Modular product of one exponent window. Chunks of VEC_LEN residues are
// multiplied with kernel_float::vec. A term below the window is skipped.
__device__ uint32_t vec_modular_product(const gpr::linalg::SchemeIIIntegers& scaled, uint32_t modulus)
{
    uint64_t acc = 0;
    int index = 0;
    for (; index + VEC_LEN <= scaled.length; index += VEC_LEN) {
        residue_vec left_mod(0ull);
        residue_vec right_mod(0ull);
        unsigned long long shifts[VEC_LEN];
        bool in_window[VEC_LEN];
        for (int lane = 0; lane < VEC_LEN; ++lane) {
            in_window[lane] = false;
            shifts[lane] = 0;
            if (scaled.left_sig[index + lane] == 0 || scaled.right_sig[index + lane] == 0) continue;
            const int shift = scaled.left_exp[index + lane] + scaled.right_exp[index + lane] - scaled.align_exp;
            if (shift < 0) continue;
            left_mod.set(lane, lane_residue(scaled.left_sig[index + lane], modulus));
            right_mod.set(lane, lane_residue(scaled.right_sig[index + lane], modulus));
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
    for (; index < scaled.length; ++index) {
        if (scaled.left_sig[index] == 0 || scaled.right_sig[index] == 0) continue;
        const int shift = scaled.left_exp[index] + scaled.right_exp[index] - scaled.align_exp;
        if (shift < 0) continue;
        uint64_t term = lane_residue(scaled.left_sig[index], modulus);
        term = (term * lane_residue(scaled.right_sig[index], modulus)) % modulus;
        term = (term * pow2_mod_device(shift, modulus)) % modulus;
        acc += term;
        if (acc >= modulus) acc -= modulus;
    }
    return static_cast<uint32_t>(acc);
}

// Each block owns one product. Its residue lanes meet before reconstruction,
// and the signed accumulator stays on lane zero across every exponent window.
__device__ double block_product(const double* left, const double* right, int n)
{
    __shared__ __align__(16) unsigned char raw[sizeof(gpr::linalg::SchemeIIIntegers) * 2];
    __shared__ char consumed[gpr::linalg::SchemeIIIntegers::kMaxTerms];
    __shared__ uint32_t residues[gpr::linalg::kSchemeIIModulusCount];
    __shared__ bool valid;
    __shared__ bool has_window;
    if (n < 0) return nan("");
    for (int byte = threadIdx.x; byte < static_cast<int>(sizeof(raw)); byte += blockDim.x)
        raw[byte] = 0;
    __syncthreads();
    auto* scaled = reinterpret_cast<gpr::linalg::SchemeIIIntegers*>(raw);
    auto* window = reinterpret_cast<gpr::linalg::SchemeIIIntegers*>(raw + sizeof(gpr::linalg::SchemeIIIntegers));
    gpr::linalg::ExactProductAccumulator total{};
    for (int offset = 0; offset < n;) {
        const int remaining = n - offset;
        const int count = remaining < gpr::linalg::SchemeIIIntegers::kMaxTerms
                              ? remaining : gpr::linalg::SchemeIIIntegers::kMaxTerms;
        if (threadIdx.x == 0)
            valid = gpr::linalg::scaleSchemeII(left + offset, right + offset, count, scaled);
        for (int i = threadIdx.x; i < gpr::linalg::SchemeIIIntegers::kMaxTerms; i += blockDim.x)
            consumed[i] = 0;
        __syncthreads();
        if (!valid) return nan("");
        while (true) {
            if (threadIdx.x == 0)
                has_window = gpr::linalg::takeSchemeIIWindow(*scaled, consumed, window);
            __syncthreads();
            if (!has_window) break;
            if (threadIdx.x < gpr::linalg::kSchemeIIModulusCount)
                residues[threadIdx.x] = vec_modular_product(
                    *window, gpr::linalg::schemeIIModulus(threadIdx.x));
            __syncthreads();
            if (threadIdx.x == 0)
                total.add(gpr::linalg::crtSchemeII(residues), window->align_exp);
        }
        offset += count;
    }
    return threadIdx.x == 0 ? total.value() : 0.0;
}

extern "C" __global__ void scheme_ii_product(const double* left, const double* right, int n, double* out)
{
    if (blockIdx.x != 0) return;
    const double value = block_product(left, right, n);
    if (threadIdx.x == 0) out[0] = value;
}

extern "C" __global__ void scheme_ii_products(const double* left, const double* right,
                                               const int* offsets, double* out)
{
    const int index = blockIdx.x;
    const int start = offsets[index];
    const int n = offsets[index + 1] - start;
    const double value = block_product(left + start, right + start, n);
    if (threadIdx.x == 0) out[index] = value;
}

#if !defined(__CUDACC_RTC__)
// Host operands are packed into one transfer per side. Every output retains its
// own exact accumulator, including cancellation across chunks of a long dot.
extern "C" int scheme_ii_products_launch_v1(const double* const* left,
                                            const double* const* right,
                                            const int* lengths, int count,
                                            double* out)
{
    if (count < 0 || (count > 0 && (!left || !right || !lengths || !out)))
        return static_cast<int>(cudaErrorInvalidValue);
    if (count == 0) return 0;
    try {
        std::vector<int> offsets(static_cast<size_t>(count) + 1, 0);
        for (int i = 0; i < count; ++i) {
            if (lengths[i] < 0 || (lengths[i] > 0 && (!left[i] || !right[i])) ||
                lengths[i] > INT_MAX - offsets[i])
                return static_cast<int>(cudaErrorInvalidValue);
            offsets[i + 1] = offsets[i] + lengths[i];
        }
        const int total = offsets.back();
        if (total == 0) {
            std::fill(out, out + count, 0.0);
            return 0;
        }
        std::vector<double> packed_left(total), packed_right(total), result(count);
        for (int i = 0; i < count; ++i) {
            if (lengths[i] == 0) continue;
            std::copy_n(left[i], lengths[i], packed_left.data() + offsets[i]);
            std::copy_n(right[i], lengths[i], packed_right.data() + offsets[i]);
        }
        double* device_left = nullptr;
        double* device_right = nullptr;
        double* device_out = nullptr;
        int* device_offsets = nullptr;
        const size_t bytes = sizeof(double) * static_cast<size_t>(total);
        const size_t result_bytes = sizeof(double) * static_cast<size_t>(count);
        const size_t offset_bytes = sizeof(int) * offsets.size();
        cudaError_t status = cudaMalloc(&device_left, bytes);
        if (status == cudaSuccess) status = cudaMalloc(&device_right, bytes);
        if (status == cudaSuccess) status = cudaMalloc(&device_out, result_bytes);
        if (status == cudaSuccess) status = cudaMalloc(&device_offsets, offset_bytes);
        if (status == cudaSuccess) status = cudaMemcpy(device_left, packed_left.data(), bytes, cudaMemcpyHostToDevice);
        if (status == cudaSuccess) status = cudaMemcpy(device_right, packed_right.data(), bytes, cudaMemcpyHostToDevice);
        if (status == cudaSuccess) status = cudaMemcpy(device_offsets, offsets.data(), offset_bytes, cudaMemcpyHostToDevice);
        if (status == cudaSuccess) {
            scheme_ii_products<<<count, 32>>>(device_left, device_right, device_offsets, device_out);
            status = cudaGetLastError();
        }
        if (status == cudaSuccess) status = cudaMemcpy(result.data(), device_out, result_bytes, cudaMemcpyDeviceToHost);
        for (void* buffer : {static_cast<void*>(device_left), static_cast<void*>(device_right),
                             static_cast<void*>(device_out), static_cast<void*>(device_offsets)}) {
            if (buffer != nullptr) {
                const cudaError_t freed = cudaFree(buffer);
                if (status == cudaSuccess) status = freed;
            }
        }
        if (status == cudaSuccess) std::copy(result.begin(), result.end(), out);
        return static_cast<int>(status);
    } catch (const std::bad_alloc&) {
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
}

// Version 2 retains integer totals across every chunk of an arbitrary-length
// product. The entry point lets callers reject a library with rounded chunks.
extern "C" int scheme_ii_product_launch_v2(const double* left, const double* right, int n, double* out)
{
    if (out == nullptr || n < 0 || (n > 0 && (left == nullptr || right == nullptr))) return 1;
    if (n == 0) {
        *out = 0.0;
        return 0;
    }
    double* device_left = nullptr;
    double* device_right = nullptr;
    double* device_out = nullptr;
    const size_t bytes = sizeof(double) * static_cast<size_t>(n);
    cudaError_t status = cudaMalloc(&device_left, bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_right, bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_out, sizeof(double));
    if (status == cudaSuccess) status = cudaMemcpy(device_left, left, bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_right, right, bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) {
        scheme_ii_product<<<1, 32>>>(device_left, device_right, n, device_out);
        status = cudaGetLastError();
    }
    double result = 0.0;
    if (status == cudaSuccess) status = cudaMemcpy(&result, device_out, sizeof(double), cudaMemcpyDeviceToHost);
    for (double* buffer : {device_left, device_right, device_out}) {
        if (buffer != nullptr) {
            const cudaError_t freed = cudaFree(buffer);
            if (status == cudaSuccess) status = freed;
        }
    }
    if (status == cudaSuccess) *out = result;
    return static_cast<int>(status);
}

extern "C" int scheme_ii_product_launch(const double* left, const double* right, int n, double* out)
{
    return scheme_ii_product_launch_v2(left, right, n, out);
}
#endif
