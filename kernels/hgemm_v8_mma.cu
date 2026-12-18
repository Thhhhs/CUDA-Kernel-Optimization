#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace v8 {

__device__ __forceinline__ void load_a(uint32_t (&a)[4], const half* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(addr) : "memory");
}

__device__ __forceinline__ void load_b(uint32_t (&b)[2], const half* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
        : "=r"(b[0]), "=r"(b[1]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void mma(const uint32_t (&a)[4],
                                    const uint32_t (&b)[2], float (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

} // namespace v8

template <int BM, int BN, int BK, int C_BLOCK_X, int C_BLOCK_Y>
__global__ void gemm_mma(const half* __restrict__ A, const half* __restrict__ B,
                         float* __restrict__ C, int M, int N, int K) {
    constexpr int BLOCK_SIZE = C_BLOCK_X * C_BLOCK_Y;
    constexpr int WM = 32, WN = 64;
    constexpr int TM = WM / 16, TN = WN / 8;  // 每个 warp 更新 2×8 个 16×8 的子块
    constexpr int LDA = BK + 8, LDB = BN + 8;

    __shared__ __align__(32) half As[BM][LDA];
    __shared__ __align__(32) half Bs[BK][LDB];

    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / 32, lane_id = tid % 32;
    const int row_c = (warp_id / (BN / WN)) * WM;
    const int col_c = (warp_id % (BN / WN)) * WN;

    // 寄存器顺序由 m16n8k16 规定，每个 lane 有 2×8×4 = 64 个累加值
    float Ct[TM][TN][4] = {};

    for (int k = 0; k < K; k += BK) {
        //  Global -> Shared
        #pragma unroll
        for (int t = 0; t < BM * BK / (8 * BLOCK_SIZE); ++t) {
            int q = tid + t * BLOCK_SIZE;
            int r = (q / BK) * 8 + q % 8;
            int c = (q % BK / 8) * 8;
            *reinterpret_cast<uint4*>(&As[r][c]) =*reinterpret_cast<const uint4*>(&A[(row0 + r) * K + k + c]);
        }
        #pragma unroll
        for (int t = 0; t < BK * BN / (8 * BLOCK_SIZE); ++t) {
            int q = 8 * (tid + t * BLOCK_SIZE);
            int r = q / BN, c = q % BN;
            *reinterpret_cast<uint4*>(&Bs[r][c]) =*reinterpret_cast<const uint4*>(&B[(k + r) * N + col0 + c]);
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < BK; p += 16) {
            uint32_t At[TM][4], Bt[TN][2];

            // Shared -> Register，A 的四组行首按左上、左下、右上、右下排列
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                int r = row_c + 16 * i + lane_id % 16;
                int c = p + (lane_id / 16) * 8;
                v8::load_a(At[i], &As[r][c]);
            }
            // B 只需要前 16 个 lane 提供行首，后 16 个重复地址，整个 warp 参与
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int r = p + lane_id % 16;
                int c = col_c + 8 * j;
                v8::load_b(Bt[j], &Bs[r][c]);
            }

            // Tensor Core 外积
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    v8::mma(At[i], Bt[j], Ct[i][j]);
            }
        }
        __syncthreads();  // 等所有 warp 读完这轮 As、Bs，再覆盖它们
    }

    // 每个 lane 写两对相邻列，两对之间相隔 8 行
    const int lane_row = lane_id / 4, lane_col = (lane_id % 4) * 2;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int r = row0 + row_c + 16 * i + lane_row;
            int c = col0 + col_c + 8 * j + lane_col;
            *reinterpret_cast<float2*>(&C[r * N + c]) = make_float2(Ct[i][j][0], Ct[i][j][1]);
            *reinterpret_cast<float2*>(&C[(r + 8) * N + c]) = make_float2(Ct[i][j][2], Ct[i][j][3]);
        }
    }
}
