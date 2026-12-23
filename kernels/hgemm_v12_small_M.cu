#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstring>
#include "hgemm_v10_swizzle.cu"

// 行主序 C[M,N] = A[M,K] * B[K,N]，FP16 输入，FP32 累加和输出。
namespace v115 {

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

// V11.1  K 很短时，每个线程计算一列，相邻线程读取 B 的相邻列。
__global__ void gemv_naive(const half* __restrict__ A, const half* __restrict__ B,
                           float* __restrict__ C, int M, int N, int K) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k)
        sum += __half2float(A[k]) * __half2float(B[k * N + col]);
    C[col] = sum;
}

// V11.2  block=(32,4)，每个 warp 计算一列，沿 K 分工。
__global__ void gemv_warp(const half* __restrict__ A, const half* __restrict__ B,
                          float* __restrict__ C, int M, int N, int K) {
    const int lane = threadIdx.x;
    const int col = blockIdx.x * blockDim.y + threadIdx.y;
    if (col >= N) return;  // 整个 warp 一起退出

    float sum = 0.0f;
    for (int k = lane; k < K; k += 32)
        sum += __half2float(A[k]) * __half2float(B[k * N + col]);
    sum = warp_sum(sum);
    if (lane == 0) C[col] = sum;
}

// V11.3  B 的连续维是 N。每个 lane 一次读取同一行的 8 个 half。
__global__ void gemv_vec(const half* __restrict__ A, const half* __restrict__ B,
                         float* __restrict__ C, int M, int N, int K) {
    const int lane = threadIdx.x;
    const int col = (blockIdx.x * blockDim.y + threadIdx.y) * 8;
    if (col >= N) return;

    float sum[8] = {};
    for (int k = lane; k < K; k += 32) {
        const float a = __half2float(A[k]);
        const uint4 pack = *reinterpret_cast<const uint4*>(&B[k * N + col]);
        half2 b[4];
        memcpy(b, &pack, sizeof(pack));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 x = __half22float2(b[j]);
            sum[2*j]     += a * x.x;
            sum[2*j + 1] += a * x.y;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sum[j] = warp_sum(sum[j]);
        if (lane == 0) C[col + j] = sum[j];
    }
}

// V11.4  每个线程负责同一列的 RM 行，B[k,col] 只读一次。
template <int RM>
__global__ void gemm_small_m(const half* __restrict__ A, const half* __restrict__ B,
                             float* __restrict__ C, int M, int N, int K) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * RM;
    if (col >= N) return;

    float sum[RM] = {};
    for (int k = 0; k < K; ++k) {
        const float b = __half2float(B[k * N + col]);
        #pragma unroll
        for (int i = 0; i < RM; ++i)
            if (row + i < M)
                sum[i] += __half2float(A[(row + i) * K + k]) * b;
    }
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        if (row + i < M)
            C[(row + i) * N + col] = sum[i];
}

struct Launch {
    void (*kernel)(const half*, const half*, float*, int, int, int);
    const char* name;
    dim3 block;
    int bm, bn, bk;
};

} // namespace v115

// V11.5  在 CPU 端选择一次，计时循环直接启动选好的 kernel。
// 输入来自 cudaMalloc，N 是 8 的倍数时 B 的每一行都保持 16 B 对齐。
inline v115::Launch gemm_dispatch(int M, int N, int K) {
    using namespace v115;
    if (M == 1) {
        if (K < 32)
            return {gemv_naive, "gemv_naive", dim3(128), 1, 128, 1};
        if (N % 8 == 0)
            return {gemv_vec, "gemv_vec", dim3(32, 4), 1, 32, 32};
        return {gemv_warp, "gemv_warp", dim3(32, 4), 1, 4, 32};
    }

    if (M <= 2) return {gemm_small_m<2>, "gemm_small_m", dim3(128), 2, 128, 1};
    if (M <= 4) return {gemm_small_m<4>, "gemm_small_m", dim3(128), 4, 128, 1};

    // 完整分块复用 V10 的 Tensor Core 流水线，其余尺寸按 8 行一组处理尾块。
    if (M % 128 == 0 && N % 128 == 0 && K % 16 == 0)
        return {gemm_swizzle<128, 128, 16, 16, 16>, "gemm_swizzle", dim3(16, 16), 128, 128, 16};
    return {gemm_small_m<8>, "gemm_small_m", dim3(128), 8, 128, 1};
}

#define GEMM_DISPATCH gemm_dispatch
