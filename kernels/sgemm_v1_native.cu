#include <cuda_runtime.h>

__global__ void sgemm_naive(const float* A, const float* B, float* C,int M, int N, int K)
{
    int row = threadIdx.y + blockDim.y * blockIdx.y;
    int col = threadIdx.x + blockDim.x * blockIdx.x;

    if(row < M && col < N)
    {
        float sum = 0.0f;

        for(int k=0;k<K;k++)
        {
            sum += A[row*K + k] * B[k*N + col];
        }

        C[row*N + col] = sum;
    }
}