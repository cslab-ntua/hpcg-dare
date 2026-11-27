
//@HEADER
// ***************************************************
//
// HPCG: High Performance Conjugate Gradient Benchmark
//
// Contact:
// Michael A. Heroux ( maherou@sandia.gov)
// Jack Dongarra     (dongarra@eecs.utk.edu)
// Piotr Luszczek    (luszczek@eecs.utk.edu)
//
// ***************************************************
//@HEADER

/*!
 @file Vector.hpp

 HPCG data structures for dense vectors
 */

#ifndef VECTOR_HPP
#define VECTOR_HPP
#include <cassert>
#include <cstdlib>
#if defined(__riscv_vector)
#include <cstddef>
#include <riscv_vector.h>
#endif
#include "Geometry.hpp"

struct Vector_STRUCT {
  local_int_t localLength;  //!< length of local portion of the vector
  double * values;          //!< array of values
  /*!
   This is for storing optimized data structures created in OptimizeProblem and
   used inside optimized ComputeSPMV().
   */
  void * optimizationData;

};
typedef struct Vector_STRUCT Vector;

/*!
  Initializes input vector.

  @param[in] v
  @param[in] localLength Length of local portion of input vector
 */
inline void InitializeVector(Vector & v, local_int_t localLength) {
  v.localLength = localLength;
  v.values = new double[localLength];
  v.optimizationData = 0;
  return;
}

/*!
  Fill the input vector with zero values.

  @param[inout] v - On entrance v is initialized, on exit all its values are zero.
 */
inline void ZeroVector(Vector & v) {
  local_int_t localLength = v.localLength;
  double * vv = v.values;
  for (local_int_t i=0; i<localLength; ++i) vv[i] = 0.0;
  return;
}
/*!
  Multiply (scale) a specific vector entry by a given value.

  @param[inout] v Vector to be modified
  @param[in] index Local index of entry to scale
  @param[in] value Value to scale by
 */
inline void ScaleVectorValue(Vector & v, local_int_t index, double value) {
  assert(index>=0 && index < v.localLength);
  double * vv = v.values;
  vv[index] *= value;
  return;
}
/*!
  Fill the input vector with pseudo-random values.

  @param[in] v
 */
inline void FillRandomVector(Vector & v) {
  local_int_t localLength = v.localLength;
  double * vv = v.values;
  for (local_int_t i=0; i<localLength; ++i) vv[i] = rand() / (double)(RAND_MAX) + 1.0;
  return;
}
/*!
  Copy input vector to output vector.

  @param[in] v Input vector
  @param[in] w Output vector
 */
inline void CopyVector(const Vector & v, Vector & w) {
  local_int_t localLength = v.localLength;
  assert(w.localLength >= localLength);
  double * vv = v.values;
  double * wv = w.values;
  for (local_int_t i=0; i<localLength; ++i) wv[i] = vv[i];
  return;
}

/*!
  Fill the input vector with zero values using RVV unit-stride stores
  for optimized kernels without modifying the scalar reference path.

  @param[inout] v - On entrance v is initialized, on exit all its values are zero.
 */
inline void ZeroVectorRVV(Vector & v) {
  const local_int_t localLength = v.localLength;
  if (localLength <= 0) return;
  double * vv = v.values;
#if defined(__riscv_vector)
  size_t n = static_cast<size_t>(localLength);
  const size_t vlmax = __riscv_vsetvl_e64m1(static_cast<size_t>(-1));
  // Match the initial splat length to min(n, vlmax) so coarse MG grids do not touch excess lanes.
  const size_t vl_init = (n < vlmax) ? __riscv_vsetvl_e64m1(n) : vlmax;
  const vfloat64m1_t v_zero = __riscv_vfmv_v_f_f64m1(0.0, vl_init);
  for (size_t vl; n > 0; n -= vl, vv += vl) {
    vl = __riscv_vsetvl_e64m1(n);
    __riscv_vse64_v_f64m1(vv, v_zero, vl);
  }
#else
  for (local_int_t i = 0; i < localLength; ++i) vv[i] = 0.0;
#endif
  return;
}

/*!
  Copy input vector to output vector using RVV unit-stride loads/stores
  for optimized kernels without modifying the scalar reference path.

  @param[in] v Input vector
  @param[out] w Output vector
 */
inline void CopyVectorRVV(const Vector & v, Vector & w) {
  const local_int_t localLength = v.localLength;
  assert(w.localLength >= localLength);
  if (localLength <= 0) return;
  const double * vv = v.values;
  double * wv = w.values;
#if defined(__riscv_vector)
  for (size_t n = static_cast<size_t>(localLength), vl; n > 0; n -= vl, vv += vl, wv += vl) {
    vl = __riscv_vsetvl_e64m1(n);
    vfloat64m1_t v_val = __riscv_vle64_v_f64m1(vv, vl);
    __riscv_vse64_v_f64m1(wv, v_val, vl);
  }
#else
  for (local_int_t i = 0; i < localLength; ++i) wv[i] = vv[i];
#endif
  return;
}


/*!
  Deallocates the members of the data structure of the known system matrix provided they are not 0.

  @param[in] A the known system matrix
 */
inline void DeleteVector(Vector & v) {

  delete [] v.values;
  v.localLength = 0;
  return;
}

#endif // VECTOR_HPP
