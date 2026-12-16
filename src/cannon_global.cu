#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

#include "cannon_cuda.h"

template<int TILE_SIZE>
__global__ void cannonGlobalKernel(
    const InputType* A,
    const InputType* B,
    OutputType* C,
    int N)
{
    // Local thread coordinates
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Cannon processor coordinates
    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Global matrix coordinates
    int row = blockRow * TILE_SIZE + ty;
    int col = blockCol * TILE_SIZE + tx;

    // Ignore threads outside matrix boundaries
    if (row >= N || col >= N)
        return;

    // Number of Cannon multiplication rounds
    int q = gridDim.x;

    // Thread-local accumulator
    OutputType sum = 0;

    // Initial Cannon skew
    int kBlock = (blockRow + blockCol) % q;

    // Cannon multiplication rounds
    for (int step = 0; step < q; step++)
    {
        // Starting index of current submatrix
        int kStart = kBlock * TILE_SIZE;

        // Perform local matrix multiplication
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++)
        {
            int index = kStart + k;

            // Boundary check for partial tiles
            if (index < N)
            {
                sum += static_cast<OutputType>(
                    A[static_cast<size_t>(row) * N + index]
                ) * B[static_cast<size_t>(index) * N + col];
            }
        }

        // Logically shift A left and B upward
        kBlock++;

        // Circular wraparound
        if (kBlock == q)
            kBlock = 0;
    }

    // Store accumulated result
    C[static_cast<size_t>(row) * N + col] = sum;
}

namespace
{
    void checkCuda(cudaError_t result)
    {
        if (result != cudaSuccess)
        {
            throw std::runtime_error(
                cudaGetErrorString(result)
            );
        }
    }
}

void cannonCudaGlobal(
    const InputType* A,
    const InputType* B,
    OutputType* C,
    int N,
    int tileSize)
{
    if (N <= 0 || N > 214748)
        throw std::invalid_argument("Invalid matrix size");

    if (tileSize != 8 && tileSize != 16 && tileSize != 32)
        throw std::invalid_argument("Invalid tile size");

    // Device pointers
    InputType* d_A = nullptr;
    InputType* d_B = nullptr;
    OutputType* d_C = nullptr;

    // Calculate matrix memory requirements
    size_t elements = static_cast<size_t>(N) * N;

    size_t inputBytes = elements * sizeof(InputType);
    size_t outputBytes = elements * sizeof(OutputType);

    try
    {
        // Allocate GPU global memory
        checkCuda(cudaMalloc(&d_A, inputBytes));
        checkCuda(cudaMalloc(&d_B, inputBytes));
        checkCuda(cudaMalloc(&d_C, outputBytes));

        // Transfer input matrices to GP\
        
        checkCuda(cudaMemcpy(
            d_A, A, inputBytes, cudaMemcpyHostToDevice
        ));

        checkCuda(cudaMemcpy(
            d_B, B, inputBytes, cudaMemcpyHostToDevice
        ));

        // Calculate grid dimensions
        int q = (N + tileSize - 1) / tileSize;

        dim3 threads(tileSize, tileSize);
        dim3 blocks(q, q);

        // Select templated kernel
        switch (tileSize)
        {
            case 8:
                cannonGlobalKernel<8><<<blocks, threads>>>(
                    d_A, d_B, d_C, N
                );
                break;

            case 16:
                cannonGlobalKernel<16><<<blocks, threads>>>(
                    d_A, d_B, d_C, N
                );
                break;

            case 32:
                cannonGlobalKernel<32><<<blocks, threads>>>(
                    d_A, d_B, d_C, N
                );
                break;
        }

        // Check kernel launch
        checkCuda(cudaGetLastError());

        // Wait for GPU execution
        checkCuda(cudaDeviceSynchronize());

        // Transfer output matrix to CPU
        checkCuda(cudaMemcpy(
            C, d_C, outputBytes, cudaMemcpyDeviceToHost
        ));
    }
    catch (...)
    {
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);

        throw;
    }

    // Release GPU memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}