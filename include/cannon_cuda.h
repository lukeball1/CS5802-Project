#pragma once

#include "matrix.h"

void cannonCudaShared(
    const InputType* A,
    const InputType* B,
    OutputType* C,
    int N,
    int tileSize
);

void cannonCudaGlobal(
    const InputType* A,
    const InputType* B,
    OutputType* C,
    int N,
    int tileSize
);