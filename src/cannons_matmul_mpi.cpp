#include <mpi.h>
#include <stdio.h>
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
  int rank;
  int p;

  MPI_Init(&argc,&argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &p);

  int n = (int)lround(sqrt((double)p));
  if (n * n != p); // error

  /* 1. n x n grid with wraparound. */
  MPI_Comm grid;
  int dims[2] = {n, n}, periods[2] = {1, 1}, coords[2];
  MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
  MPI_Cart_coords(grid, rank, 2, coords);
  int row = coords[0], col = coords[1];

  /* 2. Rank 0 creates A and B; process (i,j) receives A[i][j] and B[i][j]. */
  std::vector<int> A, B, C;
  if (rank == 0) {
    A = initialize_vector(n);
    B = initialize_vector(n);
    C = initialize_vector(n, true);
    // srand(1);
    for (int i = 0; i < p; i++) {
      A[i] = i+1;
      B[i] = i+1;
    }
  }
  
  int a, b, c = 0;
  MPI_Scatter(A.data(), 1, MPI_INT, &a, 1, MPI_INT, 0, grid);
  MPI_Scatter(B.data(), 1, MPI_INT, &b, 1, MPI_INT, 0, grid);

  /* 3. shift row i of A left by i, column j of B up by j. */
  int src, dst;
  MPI_Cart_shift(grid, 1, -row, &src, &dst);
  MPI_Sendrecv_replace(&a, 1, MPI_INT, dst, 0, src, 0, grid, MPI_STATUS_IGNORE);
  MPI_Cart_shift(grid, 0, -col, &src, &dst);
  MPI_Sendrecv_replace(&b, 1, MPI_INT, dst, 0, src, 0, grid, MPI_STATUS_IGNORE);

  /* 4. multiply-add, then pass a left and b up, repeat n times */
  int left, right, up, down;
  MPI_Cart_shift(grid, 1, -1, &right, &left);
  MPI_Cart_shift(grid, 0, -1, &down, &up);
  for (int step = 0; step < n; step++) {
    c += a * b;
    MPI_Sendrecv_replace(&a, 1, MPI_INT, left, 0, right, 0, grid, MPI_STATUS_IGNORE);
    MPI_Sendrecv_replace(&b, 1, MPI_INT, up, 0, down, 0, grid, MPI_STATUS_IGNORE);
  }
  
  /* 5. Gather C on rank 0, print it and verify it. */
  MPI_Gather(&c, 1, MPI_INT, C.data(), 1, MPI_INT, 0, grid);
  if (rank == 0) {
    int errors = 0;
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++) {
        int sum = 0;
        for (int k = 0; k < n; k++) sum += A[i * n + k] * B[k * n + j];
        if (sum != C[i * n + j]) errors++;
      }
    if (n <= 8) {
      print_matrix("A", A, n);
      print_matrix("B", B, n);
      print_matrix("C", C, n);
    }
    printf("n=%d: %s\n", n, errors ? "WRONG result" : "result verified");
    // free(A); free(B); free(C);
  }

  MPI_Barrier(grid);
  MPI_Comm_free(&grid);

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
  

  //gethostname(hostname,255);
  // printf("Hello world! I am process number: %d on host %s total %d \n", rank, hostname, numProcesses);

  MPI_Finalize();
  
  return 0;
}