#include<algorithm>
#include<cstddef>
#include<iostream>
#include<vector>
#include<thread>
#include "init_matrices.h"
#include "cannons_matmul_shift.h"

using namespace std;

void matrix_element(int *a, int *b, int *c) {
    *c += *a * *b;
}

void matrix_block(int *a, int *b, int *c, size_t blockSize) {
    for (size_t i = 0; i < blockSize; i++) {
        c[i] += a[i] * b[i];
    }
}

void print_matrix(const char *name, vector<int> M, int n)
{
  printf("%s =\n", name);
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) printf("%6d", M[i * n + j]);
    printf("\n");
  }
}

int main(int argc, char **argv) {
  if (argc != 3) {
    printf("Usage: %s <N> <blockSize>\n", argv[0]);
    return 1;
  }
  
  int N = stoi(argv[1]);
  int BS = stoi(argv[2]);
  if (N <= 0 || BS <= 0) {
    cerr << "Matrix size and block size must be positive." << endl;
    return 1;
  }

  vector<int> A = initialize_vector(N, false, true);
  vector<int> B = initialize_vector(N, false, true);
  vector<int> C = initialize_vector(N, true);

  initialShift(A, B, N);
  
  // print_matrix("A", A, N);
  // print_matrix("B", B, N);

  for (int step = 0; step < N; step++) {
    vector<thread> threads;
    size_t blockSize = static_cast<size_t>(BS);
    for (size_t offset = 0; offset < A.size(); offset += blockSize) {
      size_t currentBlockSize = min(blockSize, A.size() - offset);
      threads.emplace_back(matrix_block, &A[offset], &B[offset], &C[offset], currentBlockSize);
    }
    for (thread &worker : threads) {
      worker.join();
    }
    shiftValues(A, B, N);
  }

  // print_matrix("C", C, N);
  cout << C.size() << endl;

  return 0;
}