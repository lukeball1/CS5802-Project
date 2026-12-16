#include <cuda_runtime.h>
#include "cannon_cuda.h"

using Input = std::int16_t;
using Output = std::int32_t;

// Templated cannonShared<T> kernel goes here

template<int T>
__global__ void cannonShared(
    const Input* A,
    const Input* B,
    Output* C,
    int n)
{
    // Shared memory allocation
    __shared__ Input a[T][T];
    __shared__ Input b[T][T];

    // Thread coordinates
    const int x = threadIdx.x;
    const int y = threadIdx.y;

    // Cannon processor coordinates
    const int i = blockIdx.y;
    const int j = blockIdx.x;

    // Global matrix coordinates
    const int row = i * T + y;
    const int col = j * T + x;

    // Number of Cannon rounds
    const int q = gridDim.x;

    // Initial Cannon skew
    int kTile = (i + j) % q;

    Output sum = 0;

    for (int round = 0; round < q; ++round)
    {
        // Determine input tile coordinates
        const int ac = kTile * T + x;
        const int br = kTile * T + y;

        // Cooperatively load A into shared memory
        a[y][x] = (row < n && ac < n)
            ? A[std::size_t(row) * n + ac]
            : 0;

        // Cooperatively load B into shared memory
        b[y][x] = (br < n && col < n)
            ? B[std::size_t(br) * n + col]
            : 0;

        // Wait for all threads to finish loading
        __syncthreads();

        // Local submatrix multiplication
        #pragma unroll
        for (int k = 0; k < T; ++k)
        {
            sum += static_cast<Output>(a[y][k])
                 * b[k][x];
        }

        // Finish reading before overwriting shared memory
        __syncthreads();

        // Logical circular shift
        if (++kTile == q)
            kTile = 0;
    }

    // Write accumulated result to global memory
    if (row < n && col < n)
    {
        C[std::size_t(row) * n + col] = sum;
    }
}

void cannonCudaShared(
    const InputType* A,
    const InputType* B,
    OutputType* C,
    int N,
    int tileSize)
{
    // Device pointers
    InputType* d_A;
    InputType* d_B;
    OutputType* d_C;

    // Calculate memory requirements
    size_t elements = static_cast<size_t>(N) * N;

    size_t inputBytes = elements * sizeof(InputType);
    size_t outputBytes = elements * sizeof(OutputType);

    // Allocate GPU memory
    cudaMalloc(&d_A, inputBytes);
    cudaMalloc(&d_B, inputBytes);
    cudaMalloc(&d_C, outputBytes);

    // Transfer matrices to GPU
    cudaMemcpy(d_A, A, inputBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, inputBytes, cudaMemcpyHostToDevice);

    // Configure CUDA grid
    int q = (N + tileSize - 1) / tileSize;

    dim3 threads(tileSize, tileSize);
    dim3 blocks(q, q);

    // Launch appropriate kernel
    switch (tileSize)
    {
        case 8:
            cannonShared<8><<<blocks, threads>>>(
                d_A, d_B, d_C, N);
            break;

        case 16:
            cannonShared<16><<<blocks, threads>>>(
                d_A, d_B, d_C, N);
            break;

        case 32:
            cannonShared<32><<<blocks, threads>>>(
                d_A, d_B, d_C, N);
            break;
    }

    // Wait for GPU execution
    cudaDeviceSynchronize();

    // Transfer result back to CPU
    cudaMemcpy(C, d_C, outputBytes, cudaMemcpyDeviceToHost);

    // Release GPU memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

