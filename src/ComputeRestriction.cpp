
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
 @file ComputeRestriction.cpp

 HPCG routine
 */

#include "ComputeRestriction.hpp"
#include "VecOpt.hpp"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>
#ifndef HPCG_NO_OPENMP
#include <omp.h>
#endif

/**
 * Compute r_c[i] = r_f[f2c[i]] - Axf[f2c[i]] over [0, n) using contiguous
 * coarse-grid indexing for rcv/f2c and gathered fine-grid reads from rfv/Axfv.
 */
static void RestrictRange(const double * Axfv, const double * rfv, double * rcv,
                          const local_int_t * f2c, size_t n) {
  for (size_t vl; n > 0; n -= vl, rcv += vl, f2c += vl) {
    vl = __riscv_vsetvl_e64m1(n);

    vuint64m1_t idx64;
    if (sizeof(local_int_t) == 8) {
      idx64 = __riscv_vle64_v_u64m1(reinterpret_cast<const uint64_t *>(f2c), vl);
    } else {
      vuint32mf2_t idx32 = __riscv_vle32_v_u32mf2(reinterpret_cast<const uint32_t *>(f2c), vl);
      idx64 = __riscv_vzext_vf2_u64m1(idx32, vl);
    }

    idx64 = __riscv_vsll_vx_u64m1(idx64, 3, vl);

    vfloat64m1_t vrf = __riscv_vluxei64_v_f64m1(rfv, idx64, vl);
    vfloat64m1_t vaxf = __riscv_vluxei64_v_f64m1(Axfv, idx64, vl);
    vfloat64m1_t vrc = __riscv_vfsub_vv_f64m1(vrf, vaxf, vl);

    __riscv_vse64_v_f64m1(rcv, vrc, vl);
  }
}

/**
 * Compute r_c[i] = r_f[f2c[i]] - Axf[f2c[i]] over [0, n) using precomputed
 * 32-bit byte offsets in f2cOff to avoid runtime index widening and shifts.
 */
static void RestrictRangeOff(const double * Axfv, const double * rfv, double * rcv,
                             const uint32_t * f2cOff, size_t n) {
  for (size_t vl; n > 0; n -= vl, rcv += vl, f2cOff += vl) {
    vl = __riscv_vsetvl_e64m1(n);

    vuint32mf2_t off32 = __riscv_vle32_v_u32mf2(f2cOff, vl);
    vfloat64m1_t vrf = __riscv_vluxei32_v_f64m1(rfv, off32, vl);
    vfloat64m1_t vaxf = __riscv_vluxei32_v_f64m1(Axfv, off32, vl);
    vfloat64m1_t vrc = __riscv_vfsub_vv_f64m1(vrf, vaxf, vl);

    __riscv_vse64_v_f64m1(rcv, vrc, vl);
  }
}

/**
 * Dispatch a [start, start + count) slice to RestrictRangeOff when precomputed
 * byte offsets are available, or fall back to RestrictRange otherwise.
 */
static inline void RestrictSlice(const double * Axfv, const double * rfv, double * rcv,
                                 const local_int_t * f2c, const uint32_t * f2cOff,
                                 size_t start, size_t count) {
  if (f2cOff != 0) {
    RestrictRangeOff(Axfv, rfv, rcv + start, f2cOff + start, count);
  } else {
    RestrictRange(Axfv, rfv, rcv + start, f2c + start, count);
  }
}

/*!
  Routine to compute the coarse residual vector.

  @param[inout]  A - Sparse matrix object containing pointers to mgData->Axf, the fine grid matrix-vector product and mgData->rc the coarse residual vector.
  @param[in]    rf - Fine grid RHS.


  Note that the fine grid residual is never explicitly constructed.
  We only compute it for the fine grid points that will be injected into corresponding coarse grid points.

  @return Returns zero on success and a non-zero value otherwise.
*/
int ComputeRestriction(const SparseMatrix & A, const Vector & rf) {
  // isOptimized = true;
  assert(A.mgData != 0);
  const double * const Axfv = A.mgData->Axf->values;
  const double * const rfv = rf.values;
  double * const rcv = A.mgData->rc->values;
  const local_int_t * const f2c = A.mgData->f2cOperator;
  const local_int_t nc = A.mgData->rc->localLength;
  const VecOpt * const opt = static_cast<const VecOpt *>(A.optimizationData);
  const uint32_t * const f2cOff =
      (opt != 0 && !opt->f2cOff.empty() && opt->f2cOff.size() >= static_cast<size_t>(nc))
          ? opt->f2cOff.data()
          : 0;

  if (nc > 0) {
  #ifdef HPCG_NO_OPENMP
    RestrictSlice(Axfv, rfv, rcv, f2c, f2cOff, 0, static_cast<size_t>(nc));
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
        RestrictSlice(Axfv, rfv, rcv, f2c, f2cOff, start, end - start);
      }
    }
  #endif
  }

  return 0;
}
