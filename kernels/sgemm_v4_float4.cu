// 要求 M、N、K 分别能被 BM、BN、BK 整除，且满足 float4 对齐
template <int BM, int BN, int BK, int C_BLOCK_X, int C_BLOCK_Y>
__global__ void sgemm_float4(float* A, float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float As[BK][BM];
    __shared__ __align__(16) float Bs[BK][BN];

    int row0 = blockIdx.y * BM;
    int col0 = blockIdx.x * BN;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;

    constexpr int BLOCK_SIZE = C_BLOCK_X * C_BLOCK_Y;

    // 每个 Warp 内部的线程布局
    constexpr int WARP_ROWS = 4;
    constexpr int WARP_COLS = 8;

    // 每个线程负责 Tm × Tn 个输出元素
    constexpr int Tm = BM / C_BLOCK_Y;
    constexpr int Tn = BN / C_BLOCK_X;

    // 每行有多少个 Warp
    constexpr int WARPS_PER_ROW = C_BLOCK_X / WARP_COLS;

    // 当前线程属于哪个 Warp
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    // Warp 在 Block 中的位置
    int warp_row = warp_id / WARPS_PER_ROW;
    int warp_col = warp_id % WARPS_PER_ROW;

    // 线程在 Warp 中的位置
    int lane_row = lane_id / WARP_COLS;
    int lane_col = lane_id % WARP_COLS;

    // 当前线程的逻辑坐标
    int c_thread_y = warp_row * WARP_ROWS + lane_row;
    int c_thread_x = warp_col * WARP_COLS + lane_col;

    float Ct[Tm][Tn] = {0.0f};

    // K-Loop
    for (int k = 0; k < K; k += BK) {

        // Global Memory -> Shared Memory A
        // float4 加载，转置存储
        #pragma unroll
        for (int q = tid; q < BM * BK / 4; q += BLOCK_SIZE) {
            int i = q / (BK / 4);
            int j = q % (BK / 4) * 4;

            int r = row0 + i;
            int c = k + j;

            float4 a = *reinterpret_cast<const float4*>(&A[r * K + c]);

            As[j + 0][i] = a.x;
            As[j + 1][i] = a.y;
            As[j + 2][i] = a.z;
            As[j + 3][i] = a.w;
        }

        // Global Memory -> Shared Memory B
        // float4 加载，直接存储
        #pragma unroll
        for (int q = tid; q < BK * BN / 4; q += BLOCK_SIZE) {
            int i = q / (BN / 4);
            int j = q % (BN / 4) * 4;

            int r = k + i;
            int c = col0 + j;

            float4 b = *reinterpret_cast<const float4*>(&B[r * N + c]);

            *reinterpret_cast<float4*>(&Bs[i][j]) = b;
        }

        __syncthreads();

        // 外积方式计算 As × Bs
        #pragma unroll
        for (int p = 0; p < BK; p++) {
            __align__(16) float At[Tm];
            __align__(16) float Bt[Tn];

            // Shared Memory -> Register A
            #pragma unroll
            for (int i = 0; i < Tm; i += 4) {
                int row = 4 * c_thread_y + i * C_BLOCK_Y;

                *reinterpret_cast<float4*>(&At[i]) = *reinterpret_cast<const float4*>(&As[p][row]);
            }

            // Shared Memory -> Register B
            #pragma unroll
            for (int j = 0; j < Tn; j += 4) {
                int col = 4 * c_thread_x + j * C_BLOCK_X;

                *reinterpret_cast<float4*>(&Bt[j]) =*reinterpret_cast<const float4*>(&Bs[p][col]);
            }

            // Register 外积计算
            #pragma unroll
            for (int i = 0; i < Tm; i++) {
                #pragma unroll
                for (int j = 0; j < Tn; j++) {
                    Ct[i][j] += At[i] * Bt[j];
                }
            }
        }

        __syncthreads();
    }

    // float4 写回结果
    #pragma unroll
    for (int i = 0; i < Tm; i++) {
        int r = row0 + 4 * c_thread_y + (i / 4) * 4 * C_BLOCK_Y + i % 4;

        #pragma unroll
        for (int j = 0; j < Tn; j += 4) {
            int c = col0 + 4 * c_thread_x + j * C_BLOCK_X;

            float4 val = make_float4(
                Ct[i][j],
                Ct[i][j + 1],
                Ct[i][j + 2],
                Ct[i][j + 3]
            );

            *reinterpret_cast<float4*>(&C[r * N + c]) = val;
        }
    }
}