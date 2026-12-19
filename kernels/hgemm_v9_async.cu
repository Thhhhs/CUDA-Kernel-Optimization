#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
namespace v9 {

// 每条指令把 8 个连续的 half 从全局内存异步搬到共享内存
__device__ __forceinline__ void cp_async_16(half* dst, const half* src) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(addr), "l"(src) : "memory");
}

} 

template <int BM, int BN, int BK, int C_BLOCK_X, int C_BLOCK_Y>
__global__ void gemm_async(const half* __restrict__ A,const half* __restrict__ B,float* __restrict__ C, int M, int N, int K) {
    using namespace nvcuda;
    constexpr int BLOCK_SIZE = C_BLOCK_X * C_BLOCK_Y;
    constexpr int WM = 32, WN = 64;
    constexpr int TM = WM / 16, TN = WN / 16;
    constexpr int LDA = BK + 8, LDB = BN + 8;

    __shared__ __align__(32) half As[2][BM][LDA];
    __shared__ __align__(32) half Bs[2][BK][LDB];

    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / 32;
    const int row_c = (warp_id / (BN / WN)) * WM;
    const int col_c = (warp_id % (BN / WN)) * WN;

    // 每个线程把自己负责的 A 和 B 拷贝提交为同一组，调用处决定何时等待
    auto prefetch = [&](int buf, int k) {
        #pragma unroll
        for (int t = 0; t < BM * BK / (8 * BLOCK_SIZE); ++t) {
            // 相邻 8 个线程负责 A 的 8 行，每行搬 8 个 half
            const int q = tid + t * BLOCK_SIZE;
            const int r = (q / BK) * 8 + q % 8;
            const int c = (q % BK / 8) * 8;
            v9::cp_async_16(&As[buf][r][c], &A[(row0 + r) * K + k + c]);
        }
        #pragma unroll
        for (int t = 0; t < BK * BN / (8 * BLOCK_SIZE); ++t) {
            const int q = 8 * (tid + t * BLOCK_SIZE);
            const int r = q / BN, c = q % BN;
            v9::cp_async_16(&Bs[buf][r][c], &B[(k + r) * N + col0 + c]);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // 预取第 0 块。等待数据期间先清零 2×4 个累加片段
    prefetch(0, 0);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> Ct[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            wmma::fill_fragment(Ct[i][j], 0.0f);
    }

    // 只限制外层 K 循环展开，让下一轮的等待留在本轮矩阵乘加之后
    int cur = 0;
    #pragma unroll 1
    for (int k = 0; k < K; k += BK) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        // 先发出下一块拷贝，等到下一轮才等待,最后一轮只计算
        const int next = cur ^ 1;
        if (k + BK < K)
            prefetch(next, k + BK);

        // 每个 warp 每步更新 2×4 个 16×16 输出块
        #pragma unroll
        for (int p = 0; p < BK; p += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> At[TM];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> Bt[TN];

            #pragma unroll
            for (int i = 0; i < TM; ++i)
                wmma::load_matrix_sync(At[i], &As[cur][row_c + 16 * i][p], LDA);
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                wmma::load_matrix_sync(Bt[j], &Bs[cur][p][col_c + 16 * j], LDB);

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    wmma::mma_sync(Ct[i][j], At[i], Bt[j], Ct[i][j]);
            }
        }
        cur = next;
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int r = row0 + row_c + 16 * i;
            const int c = col0 + col_c + 16 * j;
            wmma::store_matrix_sync(&C[r * N + c], Ct[i][j], N, wmma::mem_row_major);
        }
    }
}
