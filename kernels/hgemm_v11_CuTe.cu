#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cute/tensor.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/algorithm/copy.hpp>
#include <cute/algorithm/gemm.hpp>

namespace v8_cute {
using namespace cute;
using H = cute::half_t;

// Global -> Shared 每线程分别复制一个 16 B 的 A 向量和 B 向量。
using Vec = Copy_Atom<UniversalCopy<cute::uint128_t>, H>;

// 行号 m = m0 + 8*m1，K 向量编号 v。tid = m0 + 16*m1 + 8*v
// 反解得 m = tid%8 + 8*(tid/16)，k = 8*((tid/8)%2)，与 V8 一致
using AThreads = Layout<Shape<Shape<_8,_16>,_2>,
                        Stride<Stride<_1,_16>,_8>>;
using CopyA = decltype(make_tiled_copy(Vec{}, AThreads{},
                                      Layout<Shape<_1,_8>>{}));

// 以 B(n,k) 访问行主序 B[k*N+n] n 连续，tid = n/8 + 16*k
using BThreads = Layout<Shape<_16,_16>, Stride<_1,_16>>;
using CopyB = decltype(make_tiled_copy(Vec{}, BThreads{},
                                      Layout<Shape<_8,_1>>{}));

// 仍由一个 warp 计算连续的 32x64 输出，LDSM_T 的 x4 表示每个 lane
// 得到 4 个 16 bit 值，即两个 32 bit 寄存器，对应原来的 x2.trans
using WarpMMA = decltype(make_tiled_mma(SM80_16x8x16_F32F16F16F32_TN{}));
using ReadA = Copy_Atom<SM75_U32x4_LDSM_N, H>;
using ReadB = Copy_Atom<SM75_U16x4_LDSM_T, H>;
using StoreC = Copy_Atom<UniversalCopy<float2>, float>;
} // namespace v8_cute

template <int BM, int BN, int BK, int C_BLOCK_X, int C_BLOCK_Y>
__global__ void gemm_CuTe(const half* __restrict__ A,const half* __restrict__ B,float* __restrict__ C, int M, int N, int K) {
    using namespace cute;
    using namespace v8_cute;
    constexpr int WM = 32, WN = 64;
    constexpr int LDA = BK + 8, LDB = BN + 8;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    const int wr = warp / (BN / WN), wc = warp % (BN / WN);
    const int by = blockIdx.y, bx = blockIdx.x;

    // 全局视图 B 的坐标顺序是 (n,k)，底层矩阵没有转置
    auto mA = make_tensor(make_gmem_ptr(reinterpret_cast<const H*>(A)), make_shape(M,K), make_stride(K,_1{}));
    auto mB = make_tensor(make_gmem_ptr(reinterpret_cast<const H*>(B)), make_shape(N,K), make_stride(_1{},N));
    auto mC = make_tensor(make_gmem_ptr(C), make_shape(M,N), make_stride(N,_1{}));

    // 固定 CTA 的 M/N 坐标，保留所有 K 块供主循环使用
    auto gA = local_tile(mA, Tile<Int<BM>,Int<BK>>{}, make_coord(by,_));
    auto gB = local_tile(mB, Tile<Int<BN>,Int<BK>>{}, make_coord(bx,_));
    auto gC = local_tile(mC, Tile<Int<BM>,Int<BN>>{}, make_coord(by,bx));

    // 共享内存沿用 V8 的单缓冲，每行额外留出 8 个 half
    __shared__ __align__(32) H As[BM * LDA];
    __shared__ __align__(32) H Bs[BK * LDB];
    auto sA = make_tensor(make_smem_ptr(As), Shape<Int<BM>,Int<BK>>{}, Stride<Int<LDA>,_1>{});
    auto sB = make_tensor(make_smem_ptr(Bs), Shape<Int<BN>,Int<BK>>{}, Stride<_1,Int<LDB>>{});

    CopyA copyA;
    CopyB copyB;
    auto thrA = copyA.get_slice(tid);
    auto thrB = copyB.get_slice(tid);
    auto srcA = thrA.partition_S(gA);
    auto srcB = thrB.partition_S(gB);
    auto dstA = thrA.partition_D(sA);
    auto dstB = thrB.partition_D(sB);

    // 先切出每个 warp 的 32x64 矩形，再用 lane 分配 fragment
    auto wA = local_tile(sA, Tile<Int<WM>,Int<BK>>{}, make_coord(wr,0));
    auto wB = local_tile(sB, Tile<Int<WN>,Int<BK>>{}, make_coord(wc,0));
    auto wC = local_tile(gC, Tile<Int<WM>,Int<WN>>{}, make_coord(wr,wc));

    WarpMMA mma;
    auto thr = mma.get_slice(lane);
    auto rA = thr.partition_fragment_A(wA);
    auto rB = thr.partition_fragment_B(wB);
    auto rC = thr.partition_fragment_C(wC);
    auto out = thr.partition_C(wC);
    clear(rC);  // 每个 lane 有 2 x 8 x 4 = 64 个 FP32 累加值，只清零一次

    // ldmatrix 的目标视图直接复用 MMA 的寄存器
    auto loadA = make_tiled_copy_A(ReadA{}, mma);
    auto loadB = make_tiled_copy_B(ReadB{}, mma);
    auto laneA = loadA.get_slice(lane);
    auto laneB = loadB.get_slice(lane);
    auto smA = laneA.partition_S(wA);
    auto smB = laneB.partition_S(wB);
    auto regA = laneA.retile_D(rA);
    auto regB = laneB.retile_D(rB);

    // 每轮 BK=16，恰好等于 MMA 指令的 K 维。
    for (int t = 0; t < K / BK; ++t) {
        cute::copy(copyA, srcA(_,_,_,t), dstA);
        cute::copy(copyB, srcB(_,_,_,t), dstB);
        __syncthreads();

        cute::copy(loadA, smA, regA);
        cute::copy(loadB, smB, regB);
        cute::gemm(mma, rA, rB, rC);  // 每 warp 执行 2 x 8 次 m16n8k16
        __syncthreads();              // 全部 warp 读完后才能覆盖 sA/sB
    }

    // 每个 16x8 分片的四个累加值分成两对，每对写回两个相邻 float
    cute::copy(StoreC{}, rC, out);
}
