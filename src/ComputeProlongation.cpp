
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
 @file ComputeProlongation.cpp

 HPCG routine
 */

#include "ComputeProlongation.hpp"
#include "VecOpt.hpp"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>
#ifndef HPCG_NO_OPENMP
#include <omp.h>
#endif

/**
 * Compute x_f[f2c[i]] += x_c[i] over coarse indices [0, n) using contiguous
 * reads for xcv/f2c and indexed updates on the full xfv vector.
 */
static void ProlongRange(const double * xcv, double * xfv,
                         const local_int_t * f2c, size_t n) {
  for (size_t vl; n > 0; n -= vl, xcv += vl, f2c += vl) {
    vl = __riscv_vsetvl_e64m1(n);

    vfloat64m1_t v_xc = __riscv_vle64_v_f64m1(xcv, vl);

    vuint64m1_t idx;
    if (sizeof(local_int_t) == 8) {
      idx = __riscv_vle64_v_u64m1(reinterpret_cast<const uint64_t *>(f2c), vl);
    } else {
      vuint32mf2_t idx32 = __riscv_vle32_v_u32mf2(reinterpret_cast<const uint32_t *>(f2c), vl);
      idx = __riscv_vzext_vf2_u64m1(idx32, vl);
    }

    idx = __riscv_vsll_vx_u64m1(idx, 3, vl);

    vfloat64m1_t v_old = __riscv_vluxei64_v_f64m1(xfv, idx, vl);
    vfloat64m1_t v_new = __riscv_vfadd_vv_f64m1(v_old, v_xc, vl);

    __riscv_vsuxei64_v_f64m1(xfv, idx, v_new, vl);
  }
}

/**
 * Accumulate x_f[f2c[i]] += x_c[i] over [0, n) using precomputed 32-bit
 * fine-grid byte offsets in f2cOff to avoid runtime index widening and shifts.
 */
static void ProlongRangeOff(const double * xcv, double * xfv,
                            const uint32_t * f2cOff, size_t n) {
  for (size_t vl; n > 0; n -= vl, xcv += vl, f2cOff += vl) {
    vl = __riscv_vsetvl_e64m1(n);

    vfloat64m1_t v_xc = __riscv_vle64_v_f64m1(xcv, vl);
    vuint32mf2_t off32 = __riscv_vle32_v_u32mf2(f2cOff, vl);
    vfloat64m1_t v_old = __riscv_vluxei32_v_f64m1(xfv, off32, vl);
    vfloat64m1_t v_new = __riscv_vfadd_vv_f64m1(v_old, v_xc, vl);

    __riscv_vsuxei32_v_f64m1(xfv, off32, v_new, vl);
  }
}

/**
 * Dispatch a [start, start + count) slice to ProlongRangeOff when precomputed
 * byte offsets are available, or fall back to ProlongRange otherwise.
 */
static inline void ProlongSlice(const double * xcv, double * xfv,
                                const local_int_t * f2c, const uint32_t * f2cOff,
                                size_t start, size_t count) {
  if (f2cOff != 0) {
    ProlongRangeOff(xcv + start, xfv, f2cOff + start, count);
  } else {
    ProlongRange(xcv + start, xfv, f2c + start, count);
  }
}

/*!
  Routine to compute the coarse residual vector.

  @param[in]  Af - Fine grid sparse matrix object containing pointers to current coarse grid correction and the f2c operator.
  @param[inout] xf - Fine grid solution vector, update with coarse grid correction.

  Note that the fine grid residual is never explicitly constructed.
  We only compute it for the fine grid points that will be injected into corresponding coarse grid points.

  @return Returns zero on success and a non-zero value otherwise.
*/

int ComputeProlongation(const SparseMatrix & Af, Vector & xf) {


  assert(Af.mgData != 0);

  const local_int_t nc = Af.mgData->rc->localLength;
  const local_int_t * const f2c = Af.mgData->f2cOperator;
  const double * const xcv = Af.mgData->xc->values;
  double * const xfv = xf.values;
  const VecOpt * const opt = static_cast<const VecOpt *>(Af.optimizationData);
  const uint32_t * const f2cOff =
      (opt != 0 && !opt->f2cOff.empty() && opt->f2cOff.size() >= static_cast<size_t>(nc))
          ? opt->f2cOff.data()
          : 0;

  if (nc > 0) {
  #ifdef HPCG_NO_OPENMP
    ProlongSlice(xcv, xfv, f2c, f2cOff, 0, static_cast<size_t>(nc));
  #else
    #pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      const int nthreads = omp_get_num_threads();
      const size_t len = static_cast<size_t>(nc);
      const size_t chunk = len / nthreads;
      const size_t start = static_cast<size_t>(tid) * chunk;
      const size_t end = (tid == nthreads - 1) ? len : start + chunk;
      if (start < end) {
        ProlongSlice(xcv, xfv, f2c, f2cOff, start, end - start);
      }
    }
  #endif
  }

  return 0;
}
