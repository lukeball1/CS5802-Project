#pragma once

#include <cstdint>
#include <vector>

using InputType = int16_t;
using OutputType = int32_t;

using InputMatrix = std::vector<InputType>;
using OutputMatrix = std::vector<OutputType>;

void generateMatrices(
    InputMatrix& A,
    InputMatrix& B,
    int N,
    unsigned int seed = 42
);