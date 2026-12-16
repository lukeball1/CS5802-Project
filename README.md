# CS5802-Project

## Execution of Parts

### MPI

Compile: `g++ -Iinclude src/cannons_matmul_sequential.cpp src/init_matrices.cpp src/cannons_matmul_shift.cpp -o exec/thr`
Execute: `./exec/seq`

### Multithreading

Compile: `g++ -Iinclude src/cannons_matmul_threads.cpp src/init_matrices.cpp src/cannons_matmul_shift.cpp -o exec/thr`
Execute: `./exec/thr`

### Sequential (Baseline)

Compile: `mpicxx -Iinclude src/cannons_matmul_mpi.cpp src/init_matrices.cpp src/cannons_matmul_shift.cpp -o exec/mpi`
Execute: `mpirun -np <processor count> exec/mpi`
