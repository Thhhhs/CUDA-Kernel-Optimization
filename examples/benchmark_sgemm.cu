// nvcc -O3 -lineinfo -std=c++17 -arch=sm_89 -I. -Iinclude examples/benchmark_sgemm.cu -lcublas -o gemm
// ./gemm 1024 1024 1024
// 默认运行 V1。V2–V6 可通过 -DGEMM_FILE=... -DGEMM_KERNEL=... 选择分块核函数。
#include "benchmark_utils.cuh"
#include <vector>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;
#if !defined(GEMM_FILE) && !defined(GEMM_KERNEL)
#define GEMM_FILE kernels/sgemm_v1_native.cu
#define GEMM_KERNEL sgemm_native
#define GEMM_NATIVE 1
#endif
#ifndef GEMM_NATIVE
#define GEMM_NATIVE 0
#endif
#define BENCH_STR_IMPL(x) #x
#define BENCH_STR(x) BENCH_STR_IMPL(x)
#include BENCH_STR(GEMM_FILE)

// ─── Launch configuration ────────────────────────────────────────────────────
// 这些宏也可以写在各自的 kernel 文件里。Block 是线程数，Tile 是 C 的行列数。

#ifndef GEMM_BLOCK_X
#define GEMM_BLOCK_X 16
#endif
#ifndef GEMM_BLOCK_Y
#define GEMM_BLOCK_Y 16
#endif
#ifndef GEMM_TILE_M
#define GEMM_TILE_M 128
#endif
#ifndef GEMM_TILE_N
#define GEMM_TILE_N 128
#endif
#ifndef GEMM_SMEM_BYTES
#define GEMM_SMEM_BYTES 0
#endif

static int run_sgemm_benchmark(const BenchOptions& opt) {
    const int M = opt.M, N = opt.N, K = opt.K;
    constexpr int bx = GEMM_BLOCK_X, by = GEMM_BLOCK_Y;
#if GEMM_NATIVE
    // V1 每个线程计算一个 C 元素，输出分块的行、列数分别等于 block.y、block.x。
    constexpr int bm = by, bn = bx;
#else
    constexpr int bm = GEMM_TILE_M, bn = GEMM_TILE_N;
#endif
    constexpr int smem = GEMM_SMEM_BYTES;
    static_assert(bx > 0 && by > 0 && 1LL*bx*by <= 1024, "Invalid block size");
    static_assert(bm > 0 && bn > 0 && smem >= 0, "Invalid tile or shared memory");
    const dim3 block(bx, by), grid((N-1)/bn+1, (M-1)/bm+1);
    const char* kernel = BENCH_STR(GEMM_KERNEL);
    printf("%s | FP32 | M=%d N=%d K=%d | block=%dx%d | tile=%dx%d\n",
           kernel, M, N, K, bx, by, bm, bn);

    // ─── Initialize matrices ─────────────────────────────────────────────────

    srand(507);
    std::vector<float> A(M*K), B(K*N), C, ref;
    mat_init_rand(A.data(), M, K);
    mat_init_rand(B.data(), K, N);

    float *d_A, *d_B, *d_C;
    const size_t bytes = size_t(M) * N * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_A, A.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, B.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, A.data(), A.size()*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B.data(), B.size()*sizeof(float), cudaMemcpyHostToDevice));

    // ─── Benchmark ───────────────────────────────────────────────────────────
    // 普通模式先跑 cuBLAS，再跑自己的 kernel。NCU 模式只跑自己的 kernel。

    cublasHandle_t handle{};
    if (!opt.profile) CUBLAS_CHECK(cublasCreate(&handle));

    GpuTimer timer;
    double lib_ms = 0, ms = 0;
    for (int run = opt.profile ? 1 : 0; run <= 1; ++run) {
        const bool reference = (run == 0);
        double times[BenchOptions::rounds]{};
        CUDA_CHECK(cudaMemset(d_C, 0xff, bytes));  // NaN 可检测漏写的元素

        // 第 0 组预热。其后每组取单次平均耗时，最终取各组中位数。
        for (int r = 0; r <= (opt.profile ? 1 : opt.rounds); ++r) {
            int count = (r == 0) ? opt.warmup : (opt.profile ? 1 : opt.reps);
            if (r && !opt.profile) timer.start();
            for (int i = 0; i < count; ++i) {
                if (reference)
                    cublas_gemm(handle, d_A, d_B, d_C, M, N, K);
                else {
#if GEMM_NATIVE
                    GEMM_KERNEL<<<grid, block, smem>>>(d_A, d_B, d_C, M, N, K);
#else
                    GEMM_KERNEL<bm, bn, 8, bx, by><<<grid, block, smem>>>(d_A, d_B, d_C, M, N, K);
#endif
                }
            }
            CUDA_CHECK(cudaGetLastError());
            if (r == 0 || opt.profile) {
                CUDA_CHECK(cudaDeviceSynchronize());
                continue;
            }
            times[r-1] = double(timer.stop()) / count;
            if (!(times[r-1] > 0)) {
                fprintf(stderr, "Increase BenchOptions::reps and retry.\n");
                return 1;
            }
        }
        if (opt.profile) break;
        std::sort(times, times + opt.rounds);
        (reference ? lib_ms : ms) = times[opt.rounds / 2];
        auto& result = reference ? ref : C;
        result.resize(M*N);
        CUDA_CHECK(cudaMemcpy(result.data(), d_C, bytes, cudaMemcpyDeviceToHost));
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    if (opt.profile) {
        printf("Profile only: %d warmups + 1 launch\n", opt.warmup);
        return 0;
    }
    CUBLAS_CHECK(cublasDestroy(handle));

    // ─── Verification and results ─────────────────────────────────────────────

    float err = max_abs_diff(C.data(), ref.data(), M*N);
    int bad = first_mismatch(C.data(), ref.data(), M*N);
    printf("cuBLAS   : %.6f ms | %.3f TFLOPS\n", lib_ms, tflops(M, N, K, lib_ms));
    printf("Kernel   : %.6f ms | max_abs_error=%.8g\n", ms, err);
    if (bad == -1) {
        printf("PASS     : %.2f GFLOPS | %.3f TFLOPS | %.2f%% of cuBLAS\n",
               gflops(M, N, K, ms), tflops(M, N, K, ms), 100*lib_ms/ms);
        if (opt.baseline_ms > 0) printf("Speedup  : %.3fx\n", opt.baseline_ms / ms);
    } else {
        printf("FAIL     : C[%d][%d]=%.8g, expected %.8g\n", bad/N, bad%N, C[bad], ref[bad]);
    }
    save_csv(opt, BENCH_STR(GEMM_FILE), kernel, block, bm, bn, smem, ms, lib_ms, err, bad == -1);
    printf("Saved    : gemm_benchmarks.csv\n");
    return bad == -1 ? 0 : 2;
}

int main(int argc, char** argv) {
    BenchOptions opt;
    if (!opt.parse(argc, argv)) {
        fprintf(stderr, "Usage: ./gemm [M N K] [--debug | --profile | --baseline-ms TIME]\n"
                        "M, N, K must be integers in [1, 16384].\n");
        return 1;
    }
    return run_sgemm_benchmark(opt);
}
