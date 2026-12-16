#include<iostream>
#include "init_matrices.h"

using namespace std;

int main() {
  // use matrix_A and matrix_B from init_matrices.hpp
  const int N = 3;

  vector<int> A = initialize_vector(N, false, true);
  vector<int> B = initialize_vector(N, false, true);
  vector<int> C = initialize_vector(N, true);

  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      C[i*N+j] = 0;
      for (int k = 0; k < N; k++) {
        C[i*N+j] += (A[i*N+k] * B[k*N+j]);
      }
    }
  }
  
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      std::cout << C[i*N+j] << ' ';
    }
    std::cout << std::endl;
  }

  return 0;
}