#include "matrix.h"
#include <random>

void generateMatrices(
    InputMatrix& A,
    InputMatrix& B,
    int N,
    unsigned int seed)
{
    size_t elements = static_cast<size_t>(N) * N;

    A.resize(elements);
    B.resize(elements);

    std::mt19937 generator(seed);

    std::uniform_int_distribution<int> distribution(0, 100);

    for (size_t i = 0; i < elements; i++)
    {
        A[i] = distribution(generator);
        B[i] = distribution(generator);
    }
}