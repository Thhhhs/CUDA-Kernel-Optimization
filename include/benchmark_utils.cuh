#pragma once

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// ─── Error checking ──────────────────────────────────────────────────────────

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t cuda_status_ = (call);                                     \
        if (cuda_status_ != cudaSuccess) {                                     \
            fprintf(stderr, "CUDA error at %s:%d — %s: %s\n",                  \
                    __FILE__, __LINE__, #call, cudaGetErrorString(cuda_status_));\
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t blas_status_ = (call);                                  \
        if (blas_status_ != CUBLAS_STATUS_SUCCESS) {                            \
            fprintf(stderr, "cuBLAS error at %s:%d — %s: code %d\n",          \
                    __FILE__, __LINE__, #call, (int)blas_status_);              \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// ─── GPU timer (default stream) ──────────────────────────────────────────────

struct GpuTimer {
    cudaEvent_t start_, stop_;

    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~GpuTimer() {
        CUDA_CHECK(cudaEventDestroy(start_));
        CUDA_CHECK(cudaEventDestroy(stop_));
    }

    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start() { CUDA_CHECK(cudaEventRecord(start_)); }

    // 返回 start() 和 stop() 之间的 GPU 耗时，单位 ms。
    float stop() {
        CUDA_CHECK(cudaEventRecord(stop_));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }
};

// ─── Matrix utilities (row-major) ────────────────────────────────────────────

inline void mat_init_rand(float* ptr, int rows, int cols) {
    for (size_t i = 0; i < size_t(rows) * cols; ++i)
        ptr[i] = float(rand()) / float(RAND_MAX) - 0.5f;
}

inline void mat_init_zero(float* ptr, int rows, int cols) {
    std::fill_n(ptr, size_t(rows) * cols, 0.f);
}

// 非有限值必须报错，避免 fmaxf 忽略 NaN 导致漏写的元素通过校验。
inline float max_abs_diff(const float* a, const float* b, int n) {
    float diff = 0.f;
    for (int i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (!std::isfinite(d)) return INFINITY;
        diff = fmaxf(diff, d);
    }
    return diff;
}

// 返回首个超出容差的位置，全部通过时返回 -1。
inline int first_mismatch(const float* got, const float* ref, int n,
                          float atol = 1e-4f, float rtol = 1e-4f) {
    for (int i = 0; i < n; ++i) {
        float d = fabsf(got[i] - ref[i]);
        if (!std::isfinite(d) || d > atol + rtol * fabsf(ref[i])) return i;
    }
    return -1;
}

// ─── Throughput ──────────────────────────────────────────────────────────────

inline double gflops(int M, int N, int K, double ms) {
    return 2.0 * M * N * K / (ms * 1e6);
}

inline double tflops(int M, int N, int K, double ms) {
    return gflops(M, N, K, ms) / 1000.0;
}

// ─── cuBLAS reference (FP32) ─────────────────────────────────────────────────

inline void cublas_gemm(cublasHandle_t handle, const float* A, const float* B,
                        float* C, int M, int N, int K) {
    const float alpha = 1.f, beta = 0.f;
    // 行主序 C = A B，按列主序计算 C^T = B^T A^T。
    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K, &alpha, B, CUDA_R_32F, N, A, CUDA_R_32F, K,
        &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
}

// ─── Benchmark options ───────────────────────────────────────────────────────

struct BenchOptions {
    int M = 1024, N = 1024, K = 1024;
    bool profile = false;
    double baseline_ms = 0;
    int warmup = 5;
    static constexpr int rounds = 5, reps = 20;

    bool parse(int argc, char** argv) {
        int pos = 1;
        if (pos < argc && argv[pos][0] != '-') {
            if (argc < 4) return false;
            for (int* dim : {&M, &N, &K}) {
                char* end = nullptr;
                long x = strtol(argv[pos++], &end, 10);
                if (*end || x < 1 || x > 16384) return false;
                *dim = int(x);
            }
        }
        if (pos == argc) return true;
        // 断点调试只启动一次目标内核，复用采集模式跳过 cuBLAS 和 CSV 写入。
        if (pos + 1 == argc && !strcmp(argv[pos], "--debug")) {
            profile = true;
            warmup = 0;
            return true;
        }
        if (pos + 1 == argc && !strcmp(argv[pos], "--profile")) {
            profile = true;
            return true;
        }
        if (pos + 2 == argc && !strcmp(argv[pos], "--baseline-ms")) {
            char* end = nullptr;
            baseline_ms = strtod(argv[pos+1], &end);
            return !*end && std::isfinite(baseline_ms) && baseline_ms > 0;
        }
        return false;
    }
};

// ─── Benchmark log ───────────────────────────────────────────────────────────

inline void save_csv(const BenchOptions& opt, const char* file, const char* kernel,
                     dim3 block, int bm, int bn, int smem,
                     double ms, double lib_ms, float err, bool pass) {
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
        << runtime << ',' << driver << ",FP32," << opt.M << ',' << opt.N << ',' << opt.K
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
}
