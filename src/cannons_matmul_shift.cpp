#include "cannons_matmul_shift.h"

void initialShift(std::vector<int> &A, std::vector<int> &B, int N) {
  for (int i = 0; i < N; i++) {
    for (int k = 0; k < i; k++) {
      int first = A[i*N];
      for (int j = 0; j < N - 1; j++) A[i*N+j] = A[i*N + j+1];
      A[i*N + N-1] = first;
    }
  }
  for (int j = 0; j < N; j++) {
    for (int k = 0; k < j; k++) {
      int first = B[j];
      for (int i = 0; i < N - 1; i++) B[i*N+j] = B[(i + 1)*N + j];
      B[(N - 1)*N+j] = first;
    }
  }
}

// Move each row of a one step left, and each column of b one step up
void shiftValues(std::vector<int> &A, std::vector<int> &B, int N) {
  for (int i = 0; i < N; i++) {
    int first = A[i*N];
    for (int j = 0; j < N - 1; j++) A[i*N+j] = A[i*N + j+1];
    A[i*N + N-1] = first;
  }
  for (int j = 0; j < N; j++) {
    int first = B[j];
    for (int i = 0; i < N - 1; i++) B[i*N+j] = B[(i + 1)*N + j];
    B[(N - 1)*N+j] = first;
  }
}