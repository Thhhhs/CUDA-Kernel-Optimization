#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace v11 {

// r、c 是逻辑行列号，c 以 half 为单位。只改变 8 个 half 组成的向量编号
// A 每行只有两个向量，行 4~7 交换左右向量，行 0~3 保持原序，每 8 行重复
template <bool Swizzle>
__host__ __device__ __forceinline__ int col_a(int r, int c) {
    if constexpr (Swizzle) return c ^ (((r >> 2) & 1) << 3);
    return c;
}

// B 每行 16 个向量，每 8 个向量为一组，组内编号与行号的低 3 位异或
template <bool Swizzle>
__host__ __device__ __forceinline__ int col_b(int r, int c) {
    if constexpr (Swizzle) return c ^ ((r & 7) << 3);
    return c;
}

__device__ __forceinline__ void copy16(half* dst, const half* src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(addr), "l"(src) : "memory");
}

__device__ __forceinline__ void commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Pending>
__device__ __forceinline__ void wait_and_sync() {
    asm volatile("cp.async.wait_group %0;" :: "n"(Pending) : "memory");
    __syncthreads();  // 所有线程的拷贝均满足等待条件，上一轮的共享内存读取也已结束
}

// 四组各 8 个 lane 分别提供左上、左下、右上、右下的 8×8 子块行首
__device__ __forceinline__ void load_a(uint32_t (&a)[4], const half* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(addr) : "memory");
}

// 一次 .x4.trans 读取左右两个 16×8 的 B，分别交给两次 m16n8k16 使用
__device__ __forceinline__ void load_b_pair(uint32_t (&left)[2],
                                             uint32_t (&right)[2], const half* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(left[0]), "=r"(left[1]), "=r"(right[0]), "=r"(right[1])
        : "r"(addr) : "memory");
}

__device__ __forceinline__ void mma(const uint32_t (&a)[4],
                                    const uint32_t (&b)[2], float (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

}

template <int BM, int BN, int BK, int C_BLOCK_X, int C_BLOCK_Y, bool SWIZZLE = true>
__global__ void gemm_swizzle(const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    static_assert(BM == 128 && BN == 128 && BK == 16, "Use tile 128x128x16");
    static_assert(C_BLOCK_X == 16 && C_BLOCK_Y == 16, "Use block(16,16)");
    constexpr int WM = 32, WN = 64;
    constexpr int TM = WM / 16, TN = WN / 8;
    constexpr int STAGES = 3;

    // 每级 A 和 B 各 4 KiB，行跨度恰好为 BK、BN，无 padding
    __shared__ __align__(32) half As[STAGES][BM][BK];
    __shared__ __align__(32) half Bs[STAGES][BK][BN];

    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const unsigned tid = threadIdx.y * C_BLOCK_X + threadIdx.x;
    const unsigned warp_id = tid / 32, lane_id = tid % 32;
    const int row_c = warp_id / (BN / WN) * WM;
    const int col_c = warp_id % (BN / WN) * WN;

    // 256 个线程各搬 A、B 的一个 16 字节向量，全局地址保持行主序
    const int ar = tid / (BK / 8), ac = tid % (BK / 8) * 8;
    const int br = tid / (BN / 8), bc = tid % (BN / 8) * 8;
    const int sa = v11::col_a<SWIZZLE>(ar, ac);
    const int sb = v11::col_b<SWIZZLE>(br, bc);
    const half* src_a = A + (size_t(row0 + ar) * K + ac);
    const half* src_b = B + (size_t(br) * N + col0 + bc);

    auto prefetch = [&](int stage, int tile) {
        const int k = tile * BK;
        v11::copy16(&As[stage][ar][sa], src_a + k);
        v11::copy16(&Bs[stage][br][sb], src_b + size_t(k) * N);
        v11::commit();  // 每个线程将本轮 A、B 两条复制合为一组
    };

    // 调用方已检查 K >= 16 且 K % 16 == 0。K=16 时只提交 T0
    const int tiles = K / BK;
    prefetch(0, 0);
    if (tiles >= 2) prefetch(1, 1);

    // 每个 lane 持有 2×8×4 个 FP32 累加值，所有 K 分块共用这一份
    float Ct[TM][TN][4] = {};

    // 每个 lane 从逻辑坐标出发，用与写入相同的 XOR 求 ldmatrix 所需的物理行首
    auto compute = [&](int stage) {
        uint32_t At[TM][4], Bt[TN][2];
        const int row = lane_id % 16;
        const int col = (lane_id / 16) * 8;
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int r = row_c + i * 16 + row;
            const int c = v11::col_a<SWIZZLE>(r, col);
            v11::load_a(At[i], &As[stage][r][c]);
        }
        #pragma unroll
        for (int j = 0; j < TN; j += 2) {
            const int c = v11::col_b<SWIZZLE>(row, col_c + j * 8 + col);
            v11::load_b_pair(Bt[j], Bt[j + 1], &Bs[stage][row][c]);
        }
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                v11::mma(At[i], Bt[j], Ct[i][j]);
        }
    };

    // 计算 t 前保证 t 已经就绪，允许 t+1 仍在搬运。先提交 t+2 再计算 t
    // 下一轮 wait_and_sync 的块同步点保证旧槽位不再被其他 warp 读取
    auto step = [&](int rd, int wr, int next) {
        v11::wait_and_sync<1>();
        prefetch(wr, next);
        compute(rd);
    };

    // 一圈处理 3 个 tile，将主循环的共享内存槽号固定成编译期常量
    int t = 0;
    #pragma unroll 1
    for (; t + 4 < tiles; t += 3) {
        step(0, 2, t + 2);
        step(1, 0, t + 3);
        step(2, 1, t + 4);
    }
    // 剩下不足一圈的预取，最多执行两次
    int rd = 0;
    #pragma unroll 1
    for (; t + 2 < tiles; ++t, ++rd)
        step(rd, rd == 0 ? 2 : rd - 1, t + 2);

    // 此后不再写共享内存，最后一个或两个 tile 只需一起等一次
    v11::wait_and_sync<0>();
    #pragma unroll 1
    for (; t < tiles; ++t) {
        compute(rd);
        rd = rd == 2 ? 0 : rd + 1;
    }

    // 同一 lane 的 4 个结果分布在相隔 8 行的两对相邻列
    const int lane_row = lane_id / 4, lane_col = (lane_id % 4) * 2;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int r = row0 + row_c + 16 * i + lane_row;
            const int c = col0 + col_c + 8 * j + lane_col;
            *reinterpret_cast<float2*>(&C[size_t(r) * N + c]) =
                make_float2(Ct[i][j][0], Ct[i][j][1]);
            *reinterpret_cast<float2*>(&C[size_t(r + 8) * N + c]) =
                make_float2(Ct[i][j][2], Ct[i][j][3]);
        }
    }
}
