#include <kernel_float.h>

// One matrix product the predict contraction already forms: a dot of two
// binary64 vectors. The stored values stay binary64. half and bfloat16 are
// only the kernel_float arithmetic. scripts/mixed_precision_host.c compiles
// this file, launches dot_f64, dot_f16, and dot_bf16, and prints
// binary64_result, half_seconds, and bfloat16_seconds.

using f64_vec = kernel_float::vec<double, 4>;
using f16_vec = kernel_float::vec<kernel_float::half_t, 4>;
using bf_vec = kernel_float::vec<kernel_float::bfloat16_t, 4>;

__device__ double dot_f64_body(const double* left, const double* right, int n)
{
    double acc = 0.0;
    int index = 0;
    for (; index + 4 <= n; index += 4) {
        f64_vec left_lane(0.0);
        f64_vec right_lane(0.0);
        for (int lane = 0; lane < 4; ++lane) {
            left_lane.set(lane, left[index + lane]);
            right_lane.set(lane, right[index + lane]);
        }
        f64_vec product = left_lane * right_lane;
        for (int lane = 0; lane < 4; ++lane)
            acc += product.get(lane);
    }
    for (; index < n; ++index)
        acc += left[index] * right[index];
    return acc;
}

__device__ double dot_f16_body(const double* left, const double* right, int n)
{
    double acc = 0.0;
    int index = 0;
    for (; index + 4 <= n; index += 4) {
        f16_vec left_lane(__float2half(0.f));
        f16_vec right_lane(__float2half(0.f));
        for (int lane = 0; lane < 4; ++lane) {
            left_lane.set(lane, __double2half(left[index + lane]));
            right_lane.set(lane, __double2half(right[index + lane]));
        }
        f16_vec product = left_lane * right_lane;
        for (int lane = 0; lane < 4; ++lane)
            acc += __half2float(product.get(lane));
    }
    for (; index < n; ++index)
        acc += __half2float(
            __hmul(__double2half(left[index]), __double2half(right[index])));
    return acc;
}

__device__ double dot_bf16_body(const double* left, const double* right, int n)
{
    double acc = 0.0;
    int index = 0;
    for (; index + 4 <= n; index += 4) {
        bf_vec left_lane(__float2bfloat16(0.f));
        bf_vec right_lane(__float2bfloat16(0.f));
        for (int lane = 0; lane < 4; ++lane) {
            left_lane.set(lane, __double2bfloat16(left[index + lane]));
            right_lane.set(lane, __double2bfloat16(right[index + lane]));
        }
        bf_vec product = left_lane * right_lane;
        for (int lane = 0; lane < 4; ++lane)
            acc += __bfloat162float(product.get(lane));
    }
    for (; index < n; ++index) {
        const float left_rounded =
            __bfloat162float(__double2bfloat16(left[index]));
        const float right_rounded =
            __bfloat162float(__double2bfloat16(right[index]));
        acc += left_rounded * right_rounded;
    }
    return acc;
}

extern "C" __global__ void dot_f64(const double* left, const double* right,
                                   int n, double* out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    out[0] = dot_f64_body(left, right, n);
}

extern "C" __global__ void dot_f16(const double* left, const double* right,
                                   int n, double* out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    out[0] = dot_f16_body(left, right, n);
}

extern "C" __global__ void dot_bf16(const double* left, const double* right,
                                    int n, double* out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    out[0] = dot_bf16_body(left, right, n);
}
