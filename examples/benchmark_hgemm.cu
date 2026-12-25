// nvcc -O3 -lineinfo -std=c++17 -arch=sm_89 -I. -Iinclude -I"$HOME/cutlass/include" examples/benchmark_hgemm.cu -lcublas -o gemm
// V12: nvcc -O3 -lineinfo -std=c++17 -arch=sm_89 -I. -Iinclude -DGEMM_FILE=kernels/hgemm_v12_small_M.cu examples/benchmark_hgemm.cu -lcublas -o gemm_dispatch
// ./gemm 1024 1024 1024
// python3 benchmarks/report.py V11 --bk 16 --repeat 5 --size 1024 1024 1024
// ncu --set full -k gemm_CuTe -s 5 -c 1 -o V11 ./gemm 1024 1024 1024 --profile
// python3 benchmarks/report.py V11 --bk 16 --size 1024 1024 1024 --ncu V11.ncu-repz

#include "benchmark_utils.cuh"
#include <cuda_fp16.h>
#include <mma.h>
#include <vector>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <ctime>

// ─── 选择 kernel。文件名和函数名分别填写，区分大小写 ──────────────────────
// 只编译 examples/benchmark_hgemm.cu。也可以通过 nvcc -DGEMM_FILE=... -DGEMM_KERNEL=... 覆盖配置。
// V11 使用 FP16 输入、FP32 累加和输出。
#ifndef GEMM_FP16
#define GEMM_FP16 1
#endif
#ifndef GEMM_FILE
#define GEMM_FILE kernels/hgemm_v11_CuTe.cu
#endif
#ifndef GEMM_KERNEL
#define GEMM_KERNEL gemm_CuTe
#endif
#ifndef GEMM_TILE_K
#define GEMM_TILE_K 16
#endif

#ifndef GEMM_TILE_K
#define GEMM_TILE_K 16
#endif


#define BENCH_STR_IMPL(x) #x
#define BENCH_STR(x) BENCH_STR_IMPL(x)
#include BENCH_STR(GEMM_FILE)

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

static int run_hgemm_benchmark(const BenchOptions& opt) {
    const int M = opt.M, N = opt.N, K = opt.K;
    constexpr int smem = GEMM_SMEM_BYTES;
#ifdef GEMM_DISPATCH
    static_assert(GEMM_FP16 == 1, "Dispatch requires FP16 inputs");
    const auto [launch, kernel, block, bm, bn, bk] = GEMM_DISPATCH(M, N, K);
    const dim3 grid((N + bn - 1) / bn, (M + bm - 1) / bm);
    const int bx = block.x, by = block.y;
#else
    constexpr int bx = GEMM_BLOCK_X, by = GEMM_BLOCK_Y;
    constexpr int bm = GEMM_TILE_M, bn = GEMM_TILE_N, bk = GEMM_TILE_K;
    static_assert(bx > 0 && by > 0 && 1LL*bx*by <= 1024, "Invalid block size");
    static_assert(bm > 0 && bn > 0 && bk > 0 && smem >= 0, "Invalid tile or shared memory");
    static_assert(GEMM_FP16 == 0 || GEMM_FP16 == 1, "GEMM_FP16 must be 0 or 1");

#if GEMM_FP16
    // 对应 V7 中每个 warp 计算 32 × 64，每个 uint4 搬运 8 个 half。
    static_assert(bm % 32 == 0 && bn % 64 == 0 && bk % 16 == 0,
                  "WMMA needs BM % 32 = BN % 64 = BK % 16 = 0");
    static_assert(bx*by == (bm/32)*(bn/64)*32, "Wrong number of warps for this tile");
    static_assert((bm*bk) % (8*bx*by) == 0 && (bk*bn) % (8*bx*by) == 0,
                  "The uint4 copies must cover every element of A and B");
#endif

    // V6、V7 都只处理完整分块，不能用向上取整的 grid 直接启动。
    if (M % bm || N % bn || K % bk) {
        fprintf(stderr, "M, N, K must be multiples of %d, %d, %d respectively.\n", bm, bn, bk);
        return 1;
    }
    const dim3 block(bx, by), grid(N/bn, M/bm);
    const char* kernel = BENCH_STR(GEMM_KERNEL);
    const auto launch = GEMM_KERNEL<bm, bn, bk, bx, by>;
#endif

#if GEMM_FP16
    using Input = half;
    constexpr auto input_type = CUDA_R_16F;
    constexpr auto compute_type = CUBLAS_COMPUTE_32F;
    constexpr const char* precision = "FP16+FP32";
#else
    using Input = float;
    constexpr auto input_type = CUDA_R_32F;
    constexpr auto compute_type = CUBLAS_COMPUTE_32F_PEDANTIC;
    constexpr const char* precision = "FP32";
#endif
    printf("%s | %s | M=%d N=%d K=%d | block=%dx%d | tile=%dx%d | BK=%d\n",
           kernel, precision, M, N, K, bx, by, bm, bn, bk);

    // ─── 初始化。同一份输入供 cuBLAS 与自写 kernel 使用，转换不计时 ──────
    const size_t na = size_t(M)*K, nb = size_t(K)*N, nc = size_t(M)*N;
    const size_t bytes = nc * sizeof(float);
    Input *d_A = nullptr, *d_B = nullptr;
    float* d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, na * sizeof(Input)));
    CUDA_CHECK(cudaMalloc(&d_B, nb * sizeof(Input)));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    srand(507);
    for (int matrix = 0; matrix < 2; ++matrix) {
        const int rows = matrix == 0 ? M : K;
        const int cols = matrix == 0 ? K : N;
        Input* dst = matrix == 0 ? d_A : d_B;
        std::vector<float> src(size_t(rows)*cols);
        mat_init_rand(src.data(), rows, cols);
#if GEMM_FP16
        std::vector<half> data(src.size());
        for (size_t i = 0; i < src.size(); ++i)
            data[i] = __float2half_rn(src[i]);
        CUDA_CHECK(cudaMemcpy(dst, data.data(), data.size()*sizeof(half), cudaMemcpyHostToDevice));
#else
        CUDA_CHECK(cudaMemcpy(dst, src.data(), src.size()*sizeof(float), cudaMemcpyHostToDevice));
#endif
    }

    // ─── 计时。普通模式先跑 cuBLAS，再跑 kernel。采集模式仅跑 kernel ─────
    cublasHandle_t handle{};
    if (!opt.profile) CUBLAS_CHECK(cublasCreate(&handle));
    const float alpha = 1.0f, beta = 0.0f;
    std::vector<float> C, ref;
    double lib_ms = 0, ms = 0;
    GpuTimer timer;

    for (int run = opt.profile ? 1 : 0; run <= 1; ++run) {
        const bool reference = (run == 0);
        double times[BenchOptions::rounds]{};
        CUDA_CHECK(cudaMemset(d_C, 0xff, bytes)); // NaN 用于发现漏写
        for (int r = 0; r <= (opt.profile ? 1 : opt.rounds); ++r) {
            const int count = (r == 0) ? opt.warmup : (opt.profile ? 1 : opt.reps);
            if (r && !opt.profile) timer.start();

            for (int i = 0; i < count; ++i) {
                if (reference) {
                    // cuBLAS 默认列主序。按 C^T = B^T A^T 计算行主序结果。
                    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        N, M, K, &alpha, d_B, input_type, N, d_A, input_type, K,
                        &beta, d_C, CUDA_R_32F, N, compute_type, CUBLAS_GEMM_DEFAULT));
                } else {
                    launch<<<grid, block, smem>>>(d_A, d_B, d_C, M, N, K);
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
        result.resize(nc);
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

    // ─── 正确性及吞吐。沿用 include/benchmark_utils.cuh 的误差判定 ───────────────────────────
    const float err = max_abs_diff(C.data(), ref.data(), M*N);
    const int bad = first_mismatch(C.data(), ref.data(), M*N);
    const bool pass = (bad == -1);
    printf("cuBLAS   : %.6f ms | %.3f TFLOPS\n", lib_ms, tflops(M, N, K, lib_ms));
    printf("Kernel   : %.6f ms | max_abs_error=%.8g\n", ms, err);
    if (pass) {
        printf("PASS     : %.2f GFLOPS | %.3f TFLOPS | %.2f%% of cuBLAS\n",
               gflops(M,N,K,ms), tflops(M,N,K,ms), 100*lib_ms/ms);
        if (opt.baseline_ms > 0) printf("Speedup  : %.3fx\n", opt.baseline_ms / ms);
    } else {
        printf("FAIL     : C[%d][%d]=%.8g, expected %.8g\n", bad/N, bad%N, C[bad], ref[bad]);
    }

    // include/benchmark_utils.cuh 的旧 save_csv 固定写 FP32。这里沿用原表头，按实际精度写入。
    const char* file = BENCH_STR(GEMM_FILE);
    cudaDeviceProp gpu{};
    int runtime = 0, driver = 0;
    CUDA_CHECK(cudaGetDeviceProperties(&gpu, 0));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaDriverGetVersion(&driver));

    std::ofstream out("gemm_benchmarks.csv", std::ios::app);
    if (!out) {
        fprintf(stderr, "Cannot open gemm_benchmarks.csv\n");
        exit(EXIT_FAILURE);
    }
    out.seekp(0, std::ios::end);
    if (out.tellp() == 0)
        out << "unix_time,gpu,cuda_runtime,driver_api,precision,M,N,K,file,kernel,"
               "block_xy,tile_mn,smem_bytes,warmup,rounds,reps,ms,TFLOPS,baseline_ms,"
               "speedup,cuBLAS_ms,cuBLAS_pct,max_abs_error,check\n";

    out << std::setprecision(10) << std::time(nullptr) << ",\"" << gpu.name << "\","
        << runtime << ',' << driver << ',' << precision << ',' << opt.M << ',' << opt.N << ',' << opt.K
        << ",\"" << file << "\",\"" << kernel << "\"," << block.x << 'x' << block.y
        << ',' << bm << 'x' << bn << ',' << smem << ',' << opt.warmup << ',' << opt.rounds
        << ',' << opt.reps << ',' << ms << ',';
    if (pass) out << tflops(opt.M, opt.N, opt.K, ms);
    out << ',';
    if (opt.baseline_ms > 0) out << opt.baseline_ms;
    out << ',';
    if (pass && opt.baseline_ms > 0) out << opt.baseline_ms / ms;
    out << ',' << lib_ms << ',';
    if (pass) out << 100 * lib_ms / ms;
    out << ',' << err << ',' << (pass ? "PASS" : "FAIL") << '\n';
    out.close();
    if (!out) {
        fprintf(stderr, "Cannot write gemm_benchmarks.csv\n");
        exit(EXIT_FAILURE);
    }
    printf("Saved    : gemm_benchmarks.csv\n");
    return pass ? 0 : 2;
}

int main(int argc, char** argv) {
    BenchOptions opt;
    if (!opt.parse(argc, argv)) {
        fprintf(stderr, "Usage: ./gemm [M N K] [--debug | --profile | --baseline-ms TIME]\n"
                        "M, N, K must be integers in [1, 16384].\n");
        return 1;
    }
    return run_hgemm_benchmark(opt);
}
