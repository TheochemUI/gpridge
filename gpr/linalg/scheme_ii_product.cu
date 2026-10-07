#include <cuda_runtime.h>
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
    if (!gpr::linalg::scaleSchemeII(left, right, n, scaled)) {
        out[0] = nan("");
        return;
    }
    char consumed[gpr::linalg::SchemeIIIntegers::kMaxTerms] = {};
    double partial[gpr::linalg::SchemeIIIntegers::kMaxTerms];
    int count = 0;
    while (gpr::linalg::takeSchemeIIWindow(*scaled, consumed, window)) {
        uint32_t residues[gpr::linalg::kSchemeIIModulusCount];
        for (int modulus_index = 0; modulus_index < gpr::linalg::kSchemeIIModulusCount; ++modulus_index) {
            residues[modulus_index] = vec_modular_product(*window, gpr::linalg::schemeIIModulus(modulus_index));
        }
        const gpr::linalg::SchemeIIWide coefficient = gpr::linalg::crtSchemeII(residues);
        partial[count] = gpr::linalg::unscaleSchemeII(coefficient, window->align_exp);
        count += 1;
    }
    double sum = 0.0;
    for (int i = count - 1; i >= 0; --i) sum += partial[i];
    out[0] = sum;
}

extern "C" int scheme_ii_product_launch(const double* left, const double* right, int n, double* out)
{
    if (out == nullptr || n < 0) return 1;
    if (n == 0) {
        *out = 0.0;
        return 0;
    }
    double* device_left = nullptr;
    double* device_right = nullptr;
    double* device_out = nullptr;
    if (cudaMalloc(&device_left, sizeof(double) * static_cast<size_t>(n)) != cudaSuccess) return 2;
    if (cudaMalloc(&device_right, sizeof(double) * static_cast<size_t>(n)) != cudaSuccess) return 2;
    if (cudaMalloc(&device_out, sizeof(double)) != cudaSuccess) return 2;
    cudaMemcpy(device_left, left, sizeof(double) * static_cast<size_t>(n), cudaMemcpyHostToDevice);
    cudaMemcpy(device_right, right, sizeof(double) * static_cast<size_t>(n), cudaMemcpyHostToDevice);
    scheme_ii_product<<<1, 32>>>(device_left, device_right, n, device_out);
    const cudaError_t synced = cudaDeviceSynchronize();
    cudaMemcpy(out, device_out, sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(device_left);
    cudaFree(device_right);
    cudaFree(device_out);
    return synced == cudaSuccess ? 0 : 3;
}
