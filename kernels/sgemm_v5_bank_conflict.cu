template <int BM, int BN, int BK, int C_BLOCK_X, int C_BLOCK_Y>
__global__ void sgemm_bank_conflict(const float* A, const float* B,float* C, int M, int N, int K) {
    constexpr int BLOCK_SIZE = C_BLOCK_X * C_BLOCK_Y;

    constexpr int WARP_ROWS = 4;
    constexpr int WARP_COLS = 8;
    constexpr int WARPS_PER_ROW = C_BLOCK_X / WARP_COLS;

    constexpr int Tm = BM / C_BLOCK_Y;
    constexpr int Tn = BN / C_BLOCK_X;

    // Padding 消除 A 转置写入时的 Bank Conflict
    __shared__ __align__(16) float As[BK][BM + 4];
    __shared__ __align__(16) float Bs[BK][BN];

    int row0 = blockIdx.y * BM;
    int col0 = blockIdx.x * BN;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;

    // 当前线程所属的 Warp
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    // Warp 在 Block 中的位置
    int warp_row = warp_id / WARPS_PER_ROW;
    int warp_col = warp_id % WARPS_PER_ROW;

    // 线程在 Warp 中的位置
    int lane_row = lane_id / WARP_COLS;
    int lane_col = lane_id % WARP_COLS;

    // 当前线程负责的子块起始坐标
    int row_c = warp_row * WARP_ROWS * Tm + lane_row * 4;
    int col_c = warp_col * WARP_COLS * Tn + lane_col * 4;

    float Ct[Tm][Tn] = {0.0f};

    // K-Loop
    for (int k = 0; k < K; k += BK) {

        // Global Memory -> Shared Memory A
        // float4 加载 + 转置存储 + Padding
        #pragma unroll
        for (int t = 0; t < BM * BK / (4 * BLOCK_SIZE); ++t) {
            int q = tid + t * BLOCK_SIZE;

            int i = q / (BK / 4);
            int j = q % (BK / 4) * 4;

            float4 a = *reinterpret_cast<const float4*>(
                &A[(row0 + i) * K + k + j]);

            As[j + 0][i] = a.x;
            As[j + 1][i] = a.y;
            As[j + 2][i] = a.z;
            As[j + 3][i] = a.w;
        }

        // Global Memory -> Shared Memory B
        #pragma unroll
        for (int t = 0; t < BK * BN / (4 * BLOCK_SIZE); ++t) {
            int q = tid + t * BLOCK_SIZE;

            int i = q / (BN / 4);
            int j = q % (BN / 4) * 4;

            *reinterpret_cast<float4*>(&Bs[i][j]) =
                *reinterpret_cast<const float4*>(
                    &B[(k + i) * N + col0 + j]);
        }

        __syncthreads();

        // 外积方式计算 As × Bs
        #pragma unroll
        for (int p = 0; p < BK; ++p) {

            __align__(16) float At[Tm], Bt[Tn];

            // Shared Memory -> Register A
            #pragma unroll
            for (int i = 0; i < Tm; i += 4) {
                int row = row_c + i * WARP_ROWS;

                *reinterpret_cast<float4*>(&At[i]) =
                    *reinterpret_cast<const float4*>(&As[p][row]);
            }

            // Shared Memory -> Register B
            #pragma unroll
            for (int j = 0; j < Tn; j += 4) {
                int col = col_c + j * WARP_COLS;

                *reinterpret_cast<float4*>(&Bt[j]) =
                    *reinterpret_cast<const float4*>(&Bs[p][col]);
            }

            // Register 外积计算
            #pragma unroll
            for (int i = 0; i < Tm; ++i) {
                #pragma unroll
                for (int j = 0; j < Tn; ++j) {
                    Ct[i][j] += At[i] * Bt[j];
                }
            }
        }

        __syncthreads();
    }

    // Register -> Global Memory
    #pragma unroll
    for (int i = 0; i < Tm; ++i) {
        int r = row0 + row_c
              + (i / 4) * 4 * WARP_ROWS + i % 4;

        #pragma unroll
        for (int j = 0; j < Tn; j += 4) {
            int c = col0 + col_c + j * WARP_COLS;

            *reinterpret_cast<float4*>(&C[r * N + c]) =
                make_float4(
                    Ct[i][j],
                    Ct[i][j + 1],
                    Ct[i][j + 2],
                    Ct[i][j + 3]
                );
        }
    }
}