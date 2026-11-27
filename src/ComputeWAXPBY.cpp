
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
 @file ComputeWAXPBY.cpp

 HPCG routine
 */

#include "ComputeWAXPBY.hpp"
// #include "ComputeWAXPBY_ref.hpp"
#include <cassert>
#include <cstddef>
#include <riscv_vector.h>
#ifndef HPCG_NO_OPENMP
#include <omp.h>
#endif

enum WaxpbyCase {
  WAXPBY_GENERAL,
  WAXPBY_ALPHA_ONE,
  WAXPBY_BETA_ONE
};

/**
 * Compute w[i] = alpha * x[i] + beta * y[i] over [0, n) using a single
 * specialized RVV strip-mine loop for each scalar weight case.
 */
template <WaxpbyCase Case>
static void WaxpbyLoop(const double * x, const double * y, double * w,
                       size_t n, double alpha, double beta) {
  for (size_t vl; n > 0; n -= vl, x += vl, y += vl, w += vl) {
    vl = __riscv_vsetvl_e64m1(n);
    vfloat64m1_t v_x = __riscv_vle64_v_f64m1(x, vl);
    vfloat64m1_t v_y = __riscv_vle64_v_f64m1(y, vl);
    vfloat64m1_t v_res;

    if (Case == WAXPBY_ALPHA_ONE) {
      v_res = __riscv_vfmacc_vf_f64m1(v_x, beta, v_y, vl);
    } else if (Case == WAXPBY_BETA_ONE) {
      v_res = __riscv_vfmacc_vf_f64m1(v_y, alpha, v_x, vl);
    } else {
      vfloat64m1_t v_tmp = __riscv_vfmul_vf_f64m1(v_x, alpha, vl);
      v_res = __riscv_vfmacc_vf_f64m1(v_tmp, beta, v_y, vl);
    }

    __riscv_vse64_v_f64m1(w, v_res, vl);
  }
}

static void WaxpbyRange(const double * x, const double * y, double * w,
                        size_t n, double alpha, double beta) {
  if (alpha == 1.0) {
    WaxpbyLoop<WAXPBY_ALPHA_ONE>(x, y, w, n, alpha, beta);
  } else if (beta == 1.0) {
    WaxpbyLoop<WAXPBY_BETA_ONE>(x, y, w, n, alpha, beta);
  } else {
    WaxpbyLoop<WAXPBY_GENERAL>(x, y, w, n, alpha, beta);
  }
}

/*!
  Routine to compute the update of a vector with the sum of two
  scaled vectors where: w = alpha*x + beta*y

  This routine calls the reference WAXPBY implementation by default, but
  can be replaced by a custom, optimized routine suited for
  the target system.

  @param[in] n the number of vector elements (on this processor)
  @param[in] alpha, beta the scalars applied to x and y respectively.
  @param[in] x, y the input vectors
  @param[out] w the output vector
  @param[out] isOptimized should be set to false if this routine uses the reference implementation (is not optimized); otherwise leave it unchanged

  @return returns 0 upon success and non-zero otherwise

  @see ComputeWAXPBY_ref
*/
int ComputeWAXPBY(const local_int_t n, const double alpha, const Vector & x,
    const double beta, const Vector & y, Vector & w, bool & isOptimized) {

  // This line and the next two lines should be removed and your version of ComputeWAXPBY should be used.
  // isOptimized = false;
  // return ComputeWAXPBY_ref(n, alpha, x, beta, y, w);

  isOptimized = true;
  assert(x.localLength >= n);
  assert(y.localLength >= n);
  assert(w.localLength >= n);

  const double * const xv = x.values;
  const double * const yv = y.values;
  double * const wv = w.values;

  if (n > 0) {
  #ifdef HPCG_NO_OPENMP
    WaxpbyRange(xv, yv, wv, static_cast<size_t>(n), alpha, beta);
  #else
    #pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      const int nthreads = omp_get_num_threads();
      const size_t len = static_cast<size_t>(n);
      const size_t chunk = len / nthreads;
      const size_t start = static_cast<size_t>(tid) * chunk;
      const size_t end = (tid == nthreads - 1) ? len : start + chunk;
      if (start < end) {
        WaxpbyRange(xv + start, yv + start, wv + start, end - start, alpha, beta);
      }
    }
  #endif
  }

  return 0;
}
