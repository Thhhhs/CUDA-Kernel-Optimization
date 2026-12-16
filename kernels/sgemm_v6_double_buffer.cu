template <int BM, int BN, int BK, int C_BLOCK_X, int C_BLOCK_Y>
__global__ void sgemm_double_buffer(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C,int M, int N, int K) {
    constexpr int BLOCK_SIZE = C_BLOCK_X * C_BLOCK_Y;
    constexpr int WARP_ROWS = 4, WARP_COLS = 8;
    constexpr int WARPS_PER_ROW = C_BLOCK_X / WARP_COLS;
    constexpr int Tm = BM / C_BLOCK_Y;
    constexpr int Tn = BN / C_BLOCK_X;
    constexpr int LOAD_A = BM * BK / (4 * BLOCK_SIZE);
    constexpr int LOAD_B = BK * BN / (4 * BLOCK_SIZE);

    // 第一级双缓冲。A 的每一行补 4 个 float，维持向量读取对齐。
    __shared__ __align__(16) float As[2][BK][BM + 4];
    __shared__ __align__(16) float Bs[2][BK][BN];

    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / 32, lane_id = tid % 32;
    const int warp_row = warp_id / WARPS_PER_ROW;
    const int warp_col = warp_id % WARPS_PER_ROW;
    const int lane_row = lane_id / WARP_COLS;
    const int lane_col = lane_id % WARP_COLS;

    const int row_c = warp_row * WARP_ROWS * Tm + lane_row * 4;
    const int col_c = warp_col * WARP_COLS * Tn + lane_col * 4;

    float4 ldg_a[LOAD_A], ldg_b[LOAD_B];
    __align__(16) float At[2][Tm], Bt[2][Tn];
    float Ct[Tm][Tn] = {};

    // 每个线程从全局内存预取下一块，暂存在寄存器中。
    auto load_global = [&](int k) {
        #pragma unroll
        for (int t = 0; t < LOAD_A; ++t) {
            int q = tid + t * BLOCK_SIZE;
            int i = q / (BK / 4);
            int j = q % (BK / 4) * 4;
            ldg_a[t] = *reinterpret_cast<const float4*>(
                &A[(row0 + i) * K + k + j]);
        }
        #pragma unroll
        for (int t = 0; t < LOAD_B; ++t) {
            int q = tid + t * BLOCK_SIZE;
            int i = q / (BN / 4);
            int j = q % (BN / 4) * 4;
            ldg_b[t] = *reinterpret_cast<const float4*>(&B[(k + i) * N + col0 + j]);
        }
    };

    // 将预取值写到指定缓冲区。A 转置，B 保持行主序。
    auto store_shared = [&](int buf) {
        #pragma unroll
        for (int t = 0; t < LOAD_A; ++t) {
            int q = tid + t * BLOCK_SIZE;
            int i = q / (BK / 4);
            int j = q % (BK / 4) * 4;
            As[buf][j + 0][i] = ldg_a[t].x;
            As[buf][j + 1][i] = ldg_a[t].y;
            As[buf][j + 2][i] = ldg_a[t].z;
            As[buf][j + 3][i] = ldg_a[t].w;
        }
        #pragma unroll
        for (int t = 0; t < LOAD_B; ++t) {
            int q = tid + t * BLOCK_SIZE;
            int i = q / (BN / 4);
            int j = q % (BN / 4) * 4;
            *reinterpret_cast<float4*>(&Bs[buf][i][j]) = ldg_b[t];
        }
    };

    // 第二级双缓冲。第 p 步使用第 p % 2 组寄存器。
    auto load_reg = [&](int buf, int p) {
        int slot = p & 1;
        #pragma unroll
        for (int i = 0; i < Tm; i += 4) {
            int row = row_c + i * WARP_ROWS;
            *reinterpret_cast<float4*>(&At[slot][i]) =*reinterpret_cast<const float4*>(&As[buf][p][row]);
        }
        #pragma unroll
        for (int j = 0; j < Tn; j += 4) {
            int col = col_c + j * WARP_COLS;
            *reinterpret_cast<float4*>(&Bt[slot][j]) = *reinterpret_cast<const float4*>(&Bs[buf][p][col]);
        }
    };

    // 启动流水线。第一个 K 分块先装入 0 号缓冲区。
    int buf = 0;
    load_global(0);
    store_shared(buf);
    __syncthreads();

    for (int k = 0; k < K; k += BK) {
        const bool has_next = k + BK < K;
        if (has_next) load_global(k + BK);

        load_reg(buf, 0);
        #pragma unroll
        for (int p = 0; p < BK; ++p) {
            if (p + 1 < BK) load_reg(buf, p + 1);

            // 读取下一组数据的同时，用当前组做寄存器外积。
            #pragma unroll
            for (int i = 0; i < Tm; ++i) {
                #pragma unroll
                for (int j = 0; j < Tn; ++j)
                    Ct[i][j] += At[p & 1][i] * Bt[p & 1][j];
            }
        }

        // 整个 block 一起切换。最后一块不再预取、写共享内存或同步。
        if (has_next) {
            store_shared(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }

    #pragma unroll
    for (int i = 0; i < Tm; ++i) {
        int r = row0 + row_c + (i / 4) * 4 * WARP_ROWS + i % 4;
        #pragma unroll
        for (int j = 0; j < Tn; j += 4) {
            int c = col0 + col_c + j * WARP_COLS;
            *reinterpret_cast<float4*>(&C[r * N + c]) = make_float4(Ct[i][j], Ct[i][j+1], Ct[i][j+2], Ct[i][j+3]);
        }
    }
}
