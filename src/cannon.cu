using Input = std::int16_t;
using Output = std::int32_t;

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