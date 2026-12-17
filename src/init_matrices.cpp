#include "init_matrices.h"

std::vector<int> initialize_vector(int size, bool zeroes, bool simple) {
  std::vector<int> vect; 
  srand(1);
  if (zeroes) {
    for (int i = 0; i < size*size; i++) {
      vect.insert(vect.end(), 0);
    }
  } else if (simple) {
    for (int i = 0; i < size*size; i++) {
      vect.insert(vect.end(), i+1);
    }
  } else {
    for (int i = 0; i < size*size; i++) {
      vect.insert(vect.end(), rand() % 100);
    }
  }
  return vect;
}