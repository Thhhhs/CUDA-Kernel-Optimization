#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <type_traits>

// V13  无 Bias 的 SwiGLU MLP，所有矩阵均为行主序，权重按 [输出维, 输入维] 存储。
// H[M,N] = SiLU(X[M,K] * Wgate[N,K]^T) * (X[M,K] * Wup[N,K]^T)  （逐元素乘）
// Y[M,K] = H[M,N] * Wdown[K,N]^T。两次投影均用 FP32 累加，仅 H 舍入到 FP16。
namespace v13 {

__device__ __forceinline__ float swiglu(float gate, float up) {
    return (gate / (1.0f + expf(-gate))) * up;
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

// Fused=true 同时计算 Gate 和 Up，false 只计算 Down，编译时去掉第二组权重。
template <bool Fused>
using Output = std::conditional_t<Fused, half, float>;

// 小 M 或尺寸不对齐时，一个 warp 负责同一列的 RM 行，lane 沿 K 连续读权重。
template <bool Fused, int RM>
__global__ void swiglu_warp(const half* __restrict__ X, const half* __restrict__ W,
                            const half* __restrict__ Wup, Output<Fused>* __restrict__ C,
                            int M, int N, int K) {
    const int lane = threadIdx.x;
    const int col = blockIdx.x * blockDim.y + threadIdx.y;
    const int row = blockIdx.y * RM;
    if (col >= N) return;

    float sum[RM] = {}, up[RM] = {};
    for (int k = lane; k < K; k += 32) {
        const float w = __half2float(W[col * K + k]);
        float u = 0.0f;
        if constexpr (Fused) u = __half2float(Wup[col * K + k]);
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            if (row + i >= M) continue;
            const float x = __half2float(X[(row + i) * K + k]);
            sum[i] += x * w;
            if constexpr (Fused) up[i] += x * u;
        }
    }

    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        if (row + i >= M) continue;
        const int pos = (row + i) * N + col;
        const float g = warp_sum(sum[i]);
        if constexpr (Fused) {
            const float u = warp_sum(up[i]);
            if (lane == 0) C[pos] = __float2half_rn(swiglu(g, u));
        } else {
            if (lane == 0) C[pos] = g;
        }
    }
}

// 完整分块时，每个 warp 计算 16×16。行主序 W[N,K] 直接作为列主序 W^T[K,N]。
template <bool Fused>
__global__ void swiglu_wmma(const half* __restrict__ X, const half* __restrict__ W,
                            const half* __restrict__ Wup, Output<Fused>* __restrict__ C,
                            int N, int K) {
    using namespace nvcuda;
    const int warp = threadIdx.y;
    const int row = blockIdx.y * 16;
    const int col = (blockIdx.x * blockDim.y + warp) * 16;
    if (col >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> x;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> w;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sum, up;
    wmma::fill_fragment(sum, 0.0f);
    if constexpr (Fused) wmma::fill_fragment(up, 0.0f);
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(x, X + row * K + k, K);
        wmma::load_matrix_sync(w, W + col * K + k, K);
        wmma::mma_sync(sum, x, w, sum);
        if constexpr (Fused) {
            wmma::load_matrix_sync(w, Wup + col * K + k, K);
            wmma::mma_sync(up, x, w, up);
        }
    }

    if constexpr (Fused) {
        // 相同类型的累加器布局一致，在寄存器里做 SiLU 和乘法。每个 warp 独占一块共享内存。
        #pragma unroll
        for (int i = 0; i < sum.num_elements; ++i)
            sum.x[i] = swiglu(sum.x[i], up.x[i]);
        __shared__ __align__(32) float tile[4][16 * 16];
        wmma::store_matrix_sync(tile[warp], sum, 16, wmma::mem_row_major);
        __syncwarp();
        for (int i = threadIdx.x; i < 256; i += 32)
            C[(row + i / 16) * N + col + i % 16] = __float2half_rn(tile[warp][i]);
    } else {
        wmma::store_matrix_sync(C + row * N + col, sum, N, wmma::mem_row_major);
    }
}

template <bool Fused>
inline void project(const half* X, const half* W, const half* Wup, Output<Fused>* C,
                    int M, int N, int K, cudaStream_t stream) {
    const dim3 block(32, 4);
    if (M % 16 == 0 && N % 16 == 0 && K % 16 == 0) {
        const dim3 grid((N + 63) / 64, M / 16);
        swiglu_wmma<Fused><<<grid, block, 0, stream>>>(X, W, Wup, C, N, K);
    } else if (M == 1) {
        const dim3 grid((N + 3) / 4);
        swiglu_warp<Fused, 1><<<grid, block, 0, stream>>>(X, W, Wup, C, M, N, K);
    } else {
        const dim3 grid((N + 3) / 4, (M + 3) / 4);
        swiglu_warp<Fused, 4><<<grid, block, 0, stream>>>(X, W, Wup, C, M, N, K);
    }
}

// 调用方提供 cudaMalloc 分配的连续矩阵和 H 工作区，同一条流保证下投影读到完整的 H。
inline void mlp(const half* X, const half* Wgate, const half* Wup, const half* Wdown,
                half* H, float* Y, int M, int N, int K, cudaStream_t stream = nullptr) {
    project<true>(X, Wgate, Wup, H, M, N, K, stream);
    project<false>(H, Wdown, nullptr, Y, M, K, N, stream);
}

} // namespace v13
