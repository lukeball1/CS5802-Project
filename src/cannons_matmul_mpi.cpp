#include <mpi.h>
#include <iostream>
#include <stdio.h>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <random>
#include "init_matrices.h"

using namespace std;

void multiply_add(vector<int> &a, vector<int> &b, vector<int> &c, int n)
{
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      for (int k = 0; k < n; k++)
        c[i * n + j] += a[i * n + k] * b[k * n + j];
}

void reorder(vector<int> &matrix, vector<int> &blocks, int N, int q, int to_blocks)
{
  int n = N / q, idx = 0;
  for (int bi = 0; bi < q; bi++)
    for (int bj = 0; bj < q; bj++)
      for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++, idx++) {
          int pos = (bi * n + i) * N + (bj * n + j);
          if (to_blocks) blocks[idx] = matrix[pos];
          else matrix[pos] = blocks[idx];
        }
}

void print_matrix(const char *name, vector<int> &M, int n)
{
  printf("%s =\n", name);
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) printf("%6d", M[i * n + j]);
    printf("\n");
  }
}

int main(int argc, char **argv)
{
  if (argc != 2) {
    printf("Usage: %s <N>\n", argv[0]);
    return 1;
  }

  int N = stoi(argv[1]); // matrix_size
  if (N <= 0) {
    printf("Matrix size must be positive\n");
    return 1;
  }
  
  // simulate matrices provided to the program in linear vector form 
  std::vector<int> A, B, C;
  A = initialize_vector(N, false, true);
  B = initialize_vector(N, false, true);
  C = initialize_vector(N, true);

  // MPI setup
  int rank;
  int p;

  MPI_Init(&argc,&argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &p);

  int n = (int)lround(sqrt((double)p));
  if (n * n != p) {
    if (rank == 0)
      printf("Processor count must be a perfect square\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  if (N % n != 0) {
    if (rank == 0)
      printf("Matrix size must be evenly divisible by the grid dimension %d\n", n);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  /* 1. n x n grid with wraparound. */
  MPI_Comm grid;
  int dims[2] = {n, n}, periods[2] = {1, 1}, coords[2];
  MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
  MPI_Cart_coords(grid, rank, 2, coords);
  int row = coords[0], col = coords[1];

  int dispersal = N / n;
  int perProc = dispersal * dispersal;

  vector<int> a(perProc), b(perProc), c(perProc, 0);

  vector<int> A_blocks(perProc * p), B_blocks(perProc * p);
  if (rank == 0) {
    reorder(A, A_blocks, N, n, 1);
    reorder(B, B_blocks, N, n, 1);
  }

  MPI_Scatter(A_blocks.data(), perProc, MPI_INT, a.data(), perProc, MPI_INT, 0, grid);
  MPI_Scatter(B_blocks.data(), perProc, MPI_INT, b.data(), perProc, MPI_INT, 0, grid);

  /* 3. shift row i of A left by i, column j of B up by j. */
  int src, dst;
  MPI_Cart_shift(grid, 1, -row, &src, &dst);
  MPI_Sendrecv_replace(a.data(), perProc, MPI_INT,
                       dst, 0, src, 0, grid, MPI_STATUS_IGNORE);
  MPI_Cart_shift(grid, 0, -col, &src, &dst);
  MPI_Sendrecv_replace(b.data(), perProc, MPI_INT,
                       dst, 0, src, 0, grid, MPI_STATUS_IGNORE);

  /* 4. multiply-add, then pass a left and b up, repeat n times */
  int left, right, up, down;
  MPI_Cart_shift(grid, 1, -1, &right, &left);
  MPI_Cart_shift(grid, 0, -1, &down, &up);

  for (int step = 0; step < n; step++) {
    multiply_add(a, b, c, dispersal);

    MPI_Sendrecv_replace(a.data(), perProc, MPI_INT, left, 0, right, 0, grid, MPI_STATUS_IGNORE);
    MPI_Sendrecv_replace(b.data(), perProc, MPI_INT, up, 0, down, 0, grid, MPI_STATUS_IGNORE);
  }
  
  /* 5. Gather C on rank 0, print it and verify it. */
  vector<int> C_blocks(perProc * p);
  MPI_Gather(c.data(), perProc, MPI_INT,
             C_blocks.data(), perProc, MPI_INT, 0, grid);
  if (rank == 0)
    reorder(C, C_blocks, N, n, 0);
  if (rank == 0) {
    int errors = 0;
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++) {
        int sum = 0;
        for (int k = 0; k < N; k++) sum += A[i * N + k] * B[k * N + j];
        if (sum != C[i * N + j]) errors++;
      }
    // if (N <= 8) {
    //   print_matrix("A", A, N);
    //   print_matrix("B", B, N);
    //   print_matrix("C", C, N);
    // }
    // printf("n=%d: %s\n", n, errors ? "WRONG result" : "result verified");
    // free(A); free(B); free(C);
    cout << C.size() << endl;
  }

  MPI_Barrier(grid);
  MPI_Comm_free(&grid);

  MPI_Finalize();


  /*
  // PE(i , j)
  k := (i + j) mod N;
  a := a[i][k];
  b := b[k][j];
  c[i][j] := 0;
  for (l := 0; l < N; l++) {
    c[i][j] := c[i][j] + a * b;
      concurrently {
        send a to PE(i, (j + N − 1) mod N);
        send b to PE((i + N − 1) mod N, j);
      } with {
        receive a' from PE(i, (j + 1) mod N);
        receive b' from PE((i + 1) mod N, j );
      }
    a := a';
    b := b';
  }
  */
  
  return 0;
}