#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;
template <int BM, int BN, int BK, int C_BLOCK_X, int C_BLOCK_Y>
__global__ void gemm_wmma(const half* __restrict__ A,const half* __restrict__ B,float* __restrict__ C, int M, int N, int K) {
    constexpr int BLOCK_SIZE = C_BLOCK_X * C_BLOCK_Y;
    constexpr int WM = 32, WN = 64;                 // 每个 warp 的输出块
    constexpr int TM = WM / 16, TN = WN / 16;      // 每个 warp 持有 2 × 4 个 C fragment

    // As 和 Bs 都保持行主序。Bs 每行补 8 个 half，读取时用实际行跨度。
    constexpr int LDA = BK + 8, LDB = BN + 8;
    __shared__ __align__(32) half As[BM][LDA];
    __shared__ __align__(32) half Bs[BK][LDB];

    int row0 = blockIdx.y * BM;
    int col0 = blockIdx.x * BN;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int warp_id = tid / 32;
    int row_c = (warp_id / (BN / WN)) * WM;
    int col_c = (warp_id % (BN / WN)) * WN;

    // 一个 fragment 由整个 warp 共同持有。只在 K 循环之前清零
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> Ct[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            wmma::fill_fragment(Ct[i][j], 0.0f);
    }

    for (int k = 0; k < K; k += BK) {
        // Global -> Shared
        // uint4 仅用于搬运 16 字节，即 8 个连续的 half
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
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> At[TM];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> Bt[TN];

            // Shared -> fragment。warp 内的 32 个线程使用相同的起点和跨度
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                wmma::load_matrix_sync(At[i], &As[row_c + 16 * i][p], LDA);
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                wmma::load_matrix_sync(Bt[j], &Bs[p][col_c + 16 * j], LDB);

            // 2 个 A 子块与 4 个 B 子块两两组合，每步更新 8 个 C 子块
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    wmma::mma_sync(Ct[i][j], At[i], Bt[j], Ct[i][j]);
            }
        }
        __syncthreads();  // 全部 warp 读完后，下一轮才能覆盖共享内存
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int r = row0 + row_c + 16 * i;
            int c = col0 + col_c + 16 * j;
            wmma::store_matrix_sync(&C[r * N + c], Ct[i][j], N, wmma::mem_row_major);
        }
    }
}
