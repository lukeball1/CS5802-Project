#include <iostream>
#include <string>

#include "matrix.h"
#include "cannon_cuda.h"

int main(int argc, char* argv[])
{
    if (argc != 3 && argc != 4)
    {
        std::cerr << "Usage: ./cannon <N> <tileSize> [both|shared|global]\n";
        return 1;
    }

    int N = std::stoi(argv[1]);
    int tileSize = std::stoi(argv[2]);
    std::string mode = argc == 4 ? argv[3] : "both";

    if (N <= 0 || N > 214748)
    {
        std::cerr << "Invalid matrix dimension\n";
        return 1;
    }

    if (mode != "both" && mode != "shared" && mode != "global")
    {
        std::cerr << "Invalid CUDA implementation\n";
        return 1;
    }

    if (tileSize != 8 && tileSize != 16 && tileSize != 32)
    {
        std::cerr << "Invalid tile size\n";
        return 1;
    }

    InputMatrix A;
    InputMatrix B;
    OutputMatrix C;
    OutputMatrix C_global;
    if (mode == "both" || mode == "shared")
        C.resize(static_cast<size_t>(N) * N, 0);
    if (mode == "both" || mode == "global")
        C_global.resize(static_cast<size_t>(N) * N, 0);

    generateMatrices(A, B, N);
    std::cout << "Matrices generated successfully.\n";

    if (mode == "both" || mode == "shared")
    {
        cannonCudaShared(A.data(), B.data(), C.data(), N, tileSize);
        std::cout << C.size() << std::endl;
    }
    if (mode == "both" || mode == "global")
    {
        cannonCudaGlobal(A.data(), B.data(), C_global.data(), N, tileSize);
        std::cout << C_global.size() << std::endl;
    }

    // std::cout << "Multiplication complete.\n";
    // std::cout << "C[0][0] = " << C[0] << '\n';
    // std::cout << "C_global[0][0] = " << C_global[0] << '\n';
    // if (C[0] == C_global[0])
    //     std::cout << "Results match.\n";
    // else
    //     std::cout << "Results do not match.\n";

    return 0;
}