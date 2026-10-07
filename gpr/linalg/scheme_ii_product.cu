#if !defined(__CUDACC_RTC__)
#include <cuda_runtime.h>
#include <initializer_list>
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

extern "C" __global__ void scheme_ii_product(const double* left, const double* right, int n, double* out)
{
    __shared__ __align__(16) unsigned char raw[sizeof(gpr::linalg::SchemeIIIntegers) * 2];
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int byte = 0; byte < static_cast<int>(sizeof(raw)); ++byte) raw[byte] = 0;
    auto* scaled = reinterpret_cast<gpr::linalg::SchemeIIIntegers*>(raw);
    auto* window = reinterpret_cast<gpr::linalg::SchemeIIIntegers*>(raw + sizeof(gpr::linalg::SchemeIIIntegers));
    if (n < 0) {
        out[0] = nan("");
        return;
    }
    gpr::linalg::ExactProductAccumulator total{};
    for (int offset = 0; offset < n;) {
        const int remaining = n - offset;
        const int count = remaining < gpr::linalg::SchemeIIIntegers::kMaxTerms
                              ? remaining : gpr::linalg::SchemeIIIntegers::kMaxTerms;
        if (!gpr::linalg::scaleSchemeII(left + offset, right + offset, count, scaled)) {
            out[0] = nan("");
            return;
        }
        char consumed[gpr::linalg::SchemeIIIntegers::kMaxTerms] = {};
        while (gpr::linalg::takeSchemeIIWindow(*scaled, consumed, window)) {
            uint32_t residues[gpr::linalg::kSchemeIIModulusCount];
            for (int i = 0; i < gpr::linalg::kSchemeIIModulusCount; ++i)
                residues[i] = vec_modular_product(*window, gpr::linalg::schemeIIModulus(i));
            total.add(gpr::linalg::crtSchemeII(residues), window->align_exp);
        }
        offset += count;
    }
    out[0] = total.value();
}

#if !defined(__CUDACC_RTC__)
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
