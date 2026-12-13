template <int BM, int BN, int BK, int C_BLOCK_X, int C_BLOCK_Y>
__global__ void sgemm_block_tiling(float* A, float* B, float* C,int M, int N, int K) {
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

    // 计算 tileC 时的线程排布
    int c_thread_x = tid % C_BLOCK_X;
    int c_thread_y = tid / C_BLOCK_X;

    // 每个线程负责 Tm×Tn 个输出元素
    constexpr int Tm = BM / C_BLOCK_Y;
    constexpr int Tn = BN / C_BLOCK_X;
    float Ct[Tm][Tn] = {0.0f};

    // K-Loop
    for (int k = 0; k < K; k += BK) {
        #pragma unroll
        for (int i = a_thread_y; i < BM; i += A_BLOCK_Y) {
            int r = row0 + i, c = k + a_thread_x;
            As[i][a_thread_x] = (r < M && c < K) ? A[r * K + c] : 0.0f;
        }

        #pragma unroll
        for (int j = b_thread_x; j < BN; j += B_BLOCK_X) {
            int r = k + b_thread_y, c = col0 + j;
            Bs[b_thread_y][j] = (r < K && c < N) ? B[r * N + c] : 0.0f;
        }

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
                int row = c_thread_y + i * C_BLOCK_Y;
                At[i] = As[row][p];
            }

            #pragma unroll
            for(int j = 0; j < Tn; j++)
            {
                int col = c_thread_x + j * C_BLOCK_X;
                Bt[j] = Bs[p][col];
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

        __syncthreads();
    }

    // 写回结果
    for (int i = 0; i < Tm; i++) {
        int r = row0 + c_thread_y + i * C_BLOCK_Y;
        for (int j = 0; j < Tn; j++) {
            int c = col0 + c_thread_x + j * C_BLOCK_X;
            if (r < M && c < N) C[r * N + c] = Ct[i][j];
        }
    }
}