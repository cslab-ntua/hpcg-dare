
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
 @file ComputeDotProduct.cpp

 HPCG routine
 */

#include "ComputeDotProduct.hpp"
// #include "ComputeDotProduct_ref.hpp"
#ifndef HPCG_NO_MPI
#include <mpi.h>
#include "mytimer.hpp"
#endif
#include <cassert>
#include <cstddef>
#include <riscv_vector.h>
#ifndef HPCG_NO_OPENMP
#include <omp.h>
#endif

/**
 * Compute dot product over [0, n) using VLMAX-only vector accumulation and
 * folding any final partial strip through the reduction's scalar operand so
 * the result never depends on tail-agnostic elements.
 */
template <bool SameVec>
static double DotRange(const double * x, const double * y, size_t n) {
  const size_t vlmax = __riscv_vsetvl_e64m1(static_cast<size_t>(-1));
  vfloat64m1_t v_res = __riscv_vfmv_s_f_f64m1(0.0, __riscv_vsetvl_e64m1(1));
  if (n >= vlmax) {
    vfloat64m1_t v_acc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    if (SameVec) {
      for (; n >= vlmax; n -= vlmax, x += vlmax) {
        vfloat64m1_t v_x = __riscv_vle64_v_f64m1(x, vlmax);
        v_acc = __riscv_vfmacc_vv_f64m1(v_acc, v_x, v_x, vlmax);
      }
    } else {
      for (; n >= vlmax; n -= vlmax, x += vlmax, y += vlmax) {
        vfloat64m1_t v_x = __riscv_vle64_v_f64m1(x, vlmax);
        vfloat64m1_t v_y = __riscv_vle64_v_f64m1(y, vlmax);
        v_acc = __riscv_vfmacc_vv_f64m1(v_acc, v_x, v_y, vlmax);
      }
    }
    v_res = __riscv_vfredusum_vs_f64m1_f64m1(v_acc, v_res, vlmax);
  }
  if (n > 0) {
    const size_t vl = __riscv_vsetvl_e64m1(n);
    vfloat64m1_t v_x = __riscv_vle64_v_f64m1(x, vl);
    vfloat64m1_t v_prod;
    if (SameVec) {
      v_prod = __riscv_vfmul_vv_f64m1(v_x, v_x, vl);
    } else {
      vfloat64m1_t v_y = __riscv_vle64_v_f64m1(y, vl);
      v_prod = __riscv_vfmul_vv_f64m1(v_x, v_y, vl);
    }
    v_res = __riscv_vfredusum_vs_f64m1_f64m1(v_prod, v_res, vl);
  }
  return __riscv_vfmv_f_s_f64m1_f64(v_res);
}

/*!
  Routine to compute the dot product of two vectors.

  This routine calls the reference dot-product implementation by default, but
  can be replaced by a custom routine that is optimized and better suited for
  the target system.

  @param[in]  n the number of vector elements (on this processor)
  @param[in]  x, y the input vectors
  @param[out] result a pointer to scalar value, on exit will contain the result.
  @param[out] time_allreduce the time it took to perform the communication between processes
  @param[out] isOptimized should be set to false if this routine uses the reference implementation (is not optimized); otherwise leave it unchanged

  @return returns 0 upon success and non-zero otherwise

  @see ComputeDotProduct_ref
*/
int ComputeDotProduct(const local_int_t n, const Vector & x, const Vector & y,
    double & result, double & time_allreduce, bool & isOptimized) {

  // This line and the next two lines should be removed and your version of ComputeDotProduct should be used.
  // isOptimized = false;
  // return ComputeDotProduct_ref(n, x, y, result, time_allreduce);

  isOptimized = true;
  assert(x.localLength >= n);
  assert(y.localLength >= n);

  const double * const xv = x.values;
  const double * const yv = y.values;
  const bool same_vec = (yv == xv);
  double local_result = 0.0;

  if (n > 0) {
  #ifdef HPCG_NO_OPENMP
    local_result = same_vec
        ? DotRange<true>(xv, xv, static_cast<size_t>(n))
        : DotRange<false>(xv, yv, static_cast<size_t>(n));
  #else
    #pragma omp parallel reduction(+:local_result)
    {
      const int tid = omp_get_thread_num();
      const int nthreads = omp_get_num_threads();
      const size_t len = static_cast<size_t>(n);
      const size_t chunk = len / nthreads;
      const size_t start = static_cast<size_t>(tid) * chunk;
      const size_t end = (tid == nthreads - 1) ? len : start + chunk;
      if (start < end) {
        const size_t count = end - start;
        local_result += same_vec
            ? DotRange<true>(xv + start, xv + start, count)
            : DotRange<false>(xv + start, yv + start, count);
      }
    }
  #endif
  }

  #ifndef HPCG_NO_MPI
    // Use MPI's reduce function to collect all partial sums
    double t0 = mytimer();
    double global_result = 0.0;
    MPI_Allreduce(&local_result, &global_result, 1, MPI_DOUBLE, MPI_SUM,
        MPI_COMM_WORLD);
    result = global_result;
    time_allreduce += mytimer() - t0;
  #else
    time_allreduce += 0.0;
    result = local_result;
  #endif

  return 0;

}
