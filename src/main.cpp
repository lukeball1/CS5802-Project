#include <iostream>
#include <string>

#include "matrix.h"
#include "cannon_cuda.h"

int main(int argc, char* argv[])
{
    if (argc != 3)
    {
        std::cerr << "Usage: ./cannon <N> <tileSize>\n";
        return 1;
    }

    int N = std::stoi(argv[1]);
    int tileSize = std::stoi(argv[2]);

    if (N <= 0 || N > 214748)
    {
        std::cerr << "Invalid matrix dimension\n";
        return 1;
    }

    if (tileSize != 8 && tileSize != 16 && tileSize != 32)
    {
        std::cerr << "Invalid tile size\n";
        return 1;
    }

    // Allocate host matrices
    InputMatrix A;
    InputMatrix B;

    OutputMatrix C(static_cast<size_t>(N) * N, 0);
    OutputMatrix C_global(static_cast<size_t>(N) * N, 0);

    // Generate input matrices
    generateMatrices(A, B, N);

    std::cout << "Matrices generated successfully.\n";

    // Execute CUDA implementation
    cannonCudaShared(
        A.data(),
        B.data(),
        C.data(),
        N,
        tileSize
    );

    // Logical shifting with global memory
    cannonCudaGlobal(
        A.data(),
        B.data(),
        C_global.data(),
        N,
        tileSize
    );

    std::cout << C.size() << std::endl;
    std::cout << C_global.size() << std::endl;

    // std::cout << "Multiplication complete.\n";
    // std::cout << "C[0][0] = " << C[0] << '\n';
    // std::cout << "C_global[0][0] = " << C_global[0] << '\n';
    // if (C[0] == C_global[0])
    //     std::cout << "Results match.\n";
    // else
    //     std::cout << "Results do not match.\n";

    return 0;
}