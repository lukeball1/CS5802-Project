#include <vector>
// #include "cannons_matmul_shift.h"

void initialShift(std::vector<int> &A, std::vector<int> &B, int N);

// Move each row of a one step left, and each column of b one step up
void shiftValues(std::vector<int> &A, std::vector<int> &B, int N);