#include <cuda_runtime.h>
__global__ void sgemm_naive(const float* A, const float* B, float* C,int M, int N, int K) {
    int row = blockIdx.y + blockDim.y*blockIdx.y; 
    int col = blockIdx.x + blockDim.x*blockIdx.x;
    if(row < N && col < M)
    {
        float sum = 0.0f;
        for(int k=0;k<K;k++)
        {
            sum+=A[row*k + k] * B[col * k + k];
        }
        C[row*k + col] = sum;
    }

}