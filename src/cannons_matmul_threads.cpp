#include<iostream>
#include<vector>
#include<thread>
#include "init_matrices.h"
#include "cannons_matmul_shift.h"

using namespace std;

void matrix_element(int *a, int *b, int *c) {
    *c += *a * *b;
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
  if (argc != 2) {
    printf("Usage: %s <N>\n", argv[0]);
    return 1;
  }
  
  int N = stoi(argv[1]);
  vector<int> A = initialize_vector(N, false, true);
  vector<int> B = initialize_vector(N, false, true);
  vector<int> C = initialize_vector(N, true);

  initialShift(A, B, N);
  
  // print_matrix("A", A, N);
  // print_matrix("B", B, N);

  for (int step = 0; step < N; step++) {
    thread *threads = new thread[N*N];
    for (int i = 0; i < N*N; i++) {
      threads[i] = thread(matrix_element, &A[i], &B[i], &C[i]);
    }
    for (int i = 0; i < N*N; i++) {
      threads[i].join();
    }
    shiftValues(A, B, N);
  }

  // print_matrix("C", C, N);
  cout << C.size() << endl;

  return 0;
}