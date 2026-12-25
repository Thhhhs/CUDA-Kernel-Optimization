// nvcc -O3 -lineinfo -std=c++17 -arch=sm_89 -I. -Iinclude examples/benchmark_swiglu.cu -lcublas -o swiglu
// ./swiglu 1 4096 1024     M = token 数，N = MLP 中间维度，K = 隐藏维度
// ncu -k swiglu_warp -s 10 -c 2 -o V13 ./swiglu 1 4096 1024 --profile
#include "benchmark_utils.cuh"
#include "kernels/hgemm_v13_swiglu.cu"
#include <vector>

// 对照组单独存储 Gate 和 Up，执行三次 cuBLAS GEMM 和一次逐元素运算。
__global__ void reference_activation(const float* gate, const float* up, half* H, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float sigmoid = 1.0f / (1.0f + expf(-gate[i]));
    H[i] = __float2half_rn(gate[i] * sigmoid * up[i]);
}

static void linear(cublasHandle_t handle, const half* X, const half* W, float* C,
                   int M, int N, int K) {
    const float alpha = 1.f, beta = 0.f;
    // 列主序下计算 C^T = W * X^T，行主序 W 的内存对应列主序 W^T。
    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha, W, CUDA_R_16F, K, X, CUDA_R_16F, K,
        &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

static half* random_matrix(int rows, int cols, float scale) {
    std::vector<half> data(size_t(rows) * cols);
    for (auto& x : data)
        x = __float2half_rn((float(rand()) / RAND_MAX - 0.5f) * scale);
    half* gpu;
    CUDA_CHECK(cudaMalloc(&gpu, data.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(gpu, data.data(), data.size() * sizeof(half), cudaMemcpyHostToDevice));
    return gpu;
}

template <class Run>
static double benchmark(const BenchOptions& opt, Run run) {
    for (int i = 0; i < opt.warmup; ++i) run();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    if (opt.profile) {
        run();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        return 0;
    }
    GpuTimer timer;
    double ms[BenchOptions::rounds];
    for (double& t : ms) {
        timer.start();
        for (int i = 0; i < opt.reps; ++i) run();
        CUDA_CHECK(cudaGetLastError());
        t = timer.stop() / opt.reps;
    }
    std::sort(ms, ms + opt.rounds);
    return ms[opt.rounds / 2];
}

static std::vector<float> read_hidden(const half* H, size_t count) {
    std::vector<half> data(count);
    CUDA_CHECK(cudaMemcpy(data.data(), H, count * sizeof(half), cudaMemcpyDeviceToHost));
    return std::vector<float>(data.begin(), data.end());
}

static int run_swiglu_benchmark(const BenchOptions& opt) {
    const int M = opt.M, N = opt.N, K = opt.K;
    const size_t nh = size_t(M) * N, ny = size_t(M) * K;
    printf("V13 SwiGLU | M=%d N=%d K=%d | FP16 inputs/H | FP32 accumulation/Y\n", M, N, K);

    // 权重按输入维度缩放，保持不同 K、N 下的投影数值范围相近。
    srand(507);
    half* X = random_matrix(M, K, 2.f);
    half* Wgate = random_matrix(N, K, sqrtf(12.f / K));
    half* Wup = random_matrix(N, K, sqrtf(12.f / K));
    half* Wdown = random_matrix(K, N, sqrtf(12.f / N));
    half* H;
    float* Y;
    CUDA_CHECK(cudaMalloc(&H, nh * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&Y, ny * sizeof(float)));

    double lib_ms = 0;
    std::vector<float> ref_h, ref_y;
    if (!opt.profile) {
        cublasHandle_t handle;
        CUBLAS_CHECK(cublasCreate(&handle));
        float *gate, *up;
        CUDA_CHECK(cudaMalloc(&gate, nh * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&up, nh * sizeof(float)));
        lib_ms = benchmark(opt, [&] {
            linear(handle, X, Wgate, gate, M, N, K);
            linear(handle, X, Wup, up, M, N, K);
            reference_activation<<<(nh + 255) / 256, 256>>>(gate, up, H, nh);
            linear(handle, H, Wdown, Y, M, K, N);
        });
        ref_h = read_hidden(H, nh);
        ref_y.resize(ny);
        CUDA_CHECK(cudaMemcpy(ref_y.data(), Y, ny * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(gate));
        CUDA_CHECK(cudaFree(up));
        CUBLAS_CHECK(cublasDestroy(handle));
    }

    CUDA_CHECK(cudaMemset(H, 0xff, nh * sizeof(half)));
    CUDA_CHECK(cudaMemset(Y, 0xff, ny * sizeof(float)));
    const double ms = benchmark(opt, [&] {
        v13::mlp(X, Wgate, Wup, Wdown, H, Y, M, N, K);
    });
    CUDA_CHECK(cudaFree(X));
    CUDA_CHECK(cudaFree(Wgate));
    CUDA_CHECK(cudaFree(Wup));
    CUDA_CHECK(cudaFree(Wdown));
    if (opt.profile) {
        CUDA_CHECK(cudaFree(H));
        CUDA_CHECK(cudaFree(Y));
        printf("%d warmups + 1 MLP forward (2 kernels per forward)\n", opt.warmup);
        return 0;
    }

    const auto h = read_hidden(H, nh);
    std::vector<float> y(ny);
    CUDA_CHECK(cudaMemcpy(y.data(), Y, ny * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(H));
    CUDA_CHECK(cudaFree(Y));

    // 不同归约顺序可能让 H 在 FP16 舍入边界相差一个 ULP，误差还会传递到 Y。
    const float err_h = max_abs_diff(h.data(), ref_h.data(), nh);
    const float err_y = max_abs_diff(y.data(), ref_y.data(), ny);
    const int bad_h = first_mismatch(h.data(), ref_h.data(), nh, 1e-4f, 1e-3f);
    const int bad_y = first_mismatch(y.data(), ref_y.data(), ny, 1e-3f, 1e-3f);
    const bool pass = bad_h < 0 && bad_y < 0;
    const char* check = pass ? "PASS" : "FAIL";
    // 仅统计三次矩阵乘的 FLOPs，计时包含激活和下投影。
    const double tf = 3 * tflops(M, N, K, ms);
    printf("cuBLAS + SiLU*Up  %.6f ms\nV13 MLP           %.6f ms | %.3f TFLOPS | %.3fx\n",
           lib_ms, ms, tf, lib_ms / ms);
    if (opt.baseline_ms > 0) printf("vs baseline       %.3fx\n", opt.baseline_ms / ms);
    printf("%s | max_abs_error H=%.8g Y=%.8g\n", check, err_h, err_y);
    if (bad_h >= 0) printf("H[%d,%d] %.8g expected %.8g\n", bad_h/N, bad_h%N, h[bad_h], ref_h[bad_h]);
    if (bad_y >= 0) printf("Y[%d,%d] %.8g expected %.8g\n", bad_y/K, bad_y%K, y[bad_y], ref_y[bad_y]);

    std::ofstream out("swiglu_benchmarks.csv", std::ios::app);
    out.seekp(0, std::ios::end);
    if (out.tellp() == 0)
        out << "unix_time,version,M,N,K,warmup,rounds,reps,ms,TFLOPS,cuBLAS_ms,speedup,max_abs_H,max_abs_Y,check\n";
    out << std::setprecision(10) << std::time(nullptr) << ",V13," << M << ',' << N << ',' << K
        << ',' << opt.warmup << ',' << opt.rounds << ',' << opt.reps << ',' << ms << ',' << tf
        << ',' << lib_ms << ',' << lib_ms / ms << ',' << err_h << ',' << err_y << ',' << check << '\n';
    out.close();
    if (!out) {
        fprintf(stderr, "Cannot write swiglu_benchmarks.csv\n");
        return 1;
    }
    printf("Saved swiglu_benchmarks.csv\n");
    return pass ? 0 : 2;
}

int main(int argc, char** argv) {
    BenchOptions opt;
    if (!opt.parse(argc, argv)) {
        fprintf(stderr, "Usage: ./swiglu [M N K] [--debug | --profile | --baseline-ms TIME]\n");
        return 1;
    }
    return run_swiglu_benchmark(opt);
}
