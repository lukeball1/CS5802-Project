# compile all 
g++ -Iinclude src/cannons_matmul_sequential.cpp src/init_matrices.cpp src/cannons_matmul_shift.cpp -o exec/seq
g++ -Iinclude -pthread src/cannons_matmul_threads_opt.cpp src/init_matrices.cpp src/cannons_matmul_shift.cpp -o exec/thr
mpicxx -Iinclude src/cannons_matmul_mpi.cpp src/init_matrices.cpp src/cannons_matmul_shift.cpp -o exec/mpi
if command -v nvcc >/dev/null 2>&1; then 
  nvcc -O3 -std=c++17 -Iinclude src/main.cpp src/matrix.cpp src/cannon_shared.cu src/cannon_global.cu -o exec/cannon
fi

# benchmarks 
for matrixSize in {64,256,1024,4096,16384}; do
  echo "MATRIX SIZE: $matrixSize"
  echo "Sequential: "
  time ./exec/seq $matrixSize 
  procCount=4
  if (( $matrixSize / 3 == 0 )); then 
    procCount=9
  fi 
  # echo "\nMultithreading: "
  # time ./exec/thr $matrixSize 64
  echo "\nMPI ($procCount processors): "
  time mpirun -np $procCount exec/mpi $matrixSize

  if command -v nvcc >/dev/null 2>&1; then
    ./exec/cannon $matrixSize $procCount 
  fi
  echo "---\n"
done