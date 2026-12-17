# CS5802-Project

## Execution of Parts

### Sequential (Baseline)

Compile: `g++ -Iinclude src/cannons_matmul_sequential.cpp src/init_matrices.cpp src/cannons_matmul_shift.cpp -o exec/seq`
Execute: `./exec/seq <matrix_size>`

### Multithreading

Compile: `g++ -Iinclude -pthread src/cannons_matmul_threads_opt.cpp src/init_matrices.cpp src/cannons_matmul_shift.cpp -o exec/thr`
Execute: `./exec/thr <matrix_size>`

### MPI

Compile: `mpicxx -Iinclude src/cannons_matmul_mpi.cpp src/init_matrices.cpp src/cannons_matmul_shift.cpp -o exec/mpi`
Execute: `mpirun -np <processor_count> exec/mpi <matrix_size>`

*Notes: Processor count must be square and matrix_size must be multiple of square root of processor_count*

### CUDA Shared and Global
Compile: `nvcc -O3 -std=c++17     -Iinclude     src/main.cpp     src/matrix.cpp     src/cannon_shared.cu    src/cannon_global.cu    -o exec/cannon_shared`
Execute: `./exec/cannon_shared <N> <tileSize>`