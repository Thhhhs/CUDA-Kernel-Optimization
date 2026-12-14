template <int BM, int BN, int BK, int C_BLOCK_X, int C_BLOCK_Y>
__global__ void sgemm_thread_tiling(float* A, float* B, float* C,int M, int N, int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    int row0 = blockIdx.y * BM;
    int col0 = blockIdx.x * BN;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;

    constexpr int BLOCK_SIZE = C_BLOCK_X * C_BLOCK_Y;

    // 加载 tileA 时的线程重排
    constexpr int A_BLOCK_X = BK;
    constexpr int A_BLOCK_Y = BLOCK_SIZE / A_BLOCK_X;
    int a_thread_x = tid % A_BLOCK_X;
    int a_thread_y = tid / A_BLOCK_X;

    // 加载 tileB 时的线程重排
    constexpr int B_BLOCK_Y = BK;
    constexpr int B_BLOCK_X = BLOCK_SIZE / B_BLOCK_Y;
    int b_thread_x = tid % B_BLOCK_X;
    int b_thread_y = tid / B_BLOCK_X;

    // 每个 Warp 内部的线程布局
    constexpr int WARP_ROWS = 4;
    constexpr int WARP_COLS = 8;

    // 每个线程负责 Tm × Tn 个元素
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

    // 当前线程负责的子块起始坐标
    int row_c = (warp_row * WARP_ROWS + lane_row) * Tm;
    int col_c = (warp_col * WARP_COLS + lane_col) * Tn;

    float Ct[Tm][Tn] = {0.0f};

    // K-Loop
    for (int k = 0; k < K; k += BK) {

        // Global Memory -> Shared Memory A
        #pragma unroll
        for (int i = a_thread_y; i < BM; i += A_BLOCK_Y) {
            int r = row0 + i;
            int c = k + a_thread_x;

            As[i][a_thread_x] = (r < M && c < K) ? A[r * K + c] : 0.0f;
        }

        // Global Memory -> Shared Memory B
        #pragma unroll
        for (int j = b_thread_x; j < BN; j += B_BLOCK_X) {
            int r = k + b_thread_y;
            int c = col0 + j;

            Bs[b_thread_y][j] = (r < K && c < N) ? B[r * N + c] : 0.0f;
        }

        // 等待所有线程加载完成
        __syncthreads();

        // 外积方式计算 As × Bs
        #pragma unroll
        for (int p = 0; p < BK; p++) {
            float At[Tm];
            float Bt[Tn];

            // Shared Memory -> Register
            #pragma unroll
            for(int i = 0; i < Tm; i++)
            {
                At[i] = As[row_c + i][p];
            }

            #pragma unroll
            for(int j = 0; j < Tn; j++)
            {
                Bt[j] = Bs[p][col_c + j];
            }

            // Register 外积计算
            #pragma unroll
            for(int i = 0; i < Tm; i++)
            {
                #pragma unroll
                for(int j = 0; j < Tn; j++)
                {
                    Ct[i][j] += At[i] * Bt[j];
                }
            }
        }

        // 等待所有线程计算完成
        __syncthreads();
    }

   // 写回结果
    #pragma unroll
    for (int i = 0; i < Tm; i++) {
        int r = row0 + row_c + i;

        #pragma unroll
        for (int j = 0; j < Tn; j++) {
            int c = col0 + col_c + j;

            if (r < M && c < N)
                C[r * N + c] = Ct[i][j];
        }
    }
}